# XPU 第二十階段：B70 GPU 小 shape smoke／合成 parity（item 89）— 部分完成（停止條件觸發）

日期：2026-12-23（UTC）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_PHASE19.md`（59/59 BUILT；14 個 host test 444/0；尚未跑過任何 GPU kernel）。

**本階段結果一句話**：`xpu-elementwise`（14/14）與 `xpu-fusion`（7/7）的小 shape GPU
smoke 全部 PASS（relL2 = 0 或 ~1e-9，bit-exact bf16 parity）；**`xpu-bf16-attn` 的第一個
GPU 測試讓 host process segfault 兩次並觸發兩次 `xe ... Engine reset`（BCS）** → 依
停止條件**立即停手**，其餘 module（`xmx-kernels`、`sparse-attn`、`conditioning`）的 GPU
smoke **未執行**。B70 目前開機、GPU idle、owner 容器 healthy、無 zombie；未 reboot、
未 call `xpu-smi reset`、未碰 owner venv / `~/h3-intel` / 系統套件、未 commit。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **快照** | `xpu/phase19/snapshot/` → `xpu/phase20/snapshot/`（+ `p20_smoke/`、`xpu-elementwise/src/elementwise_xpu_sycl.cpp`、deviceified `xpu-bf16-attn`）→ B70 `/tmp/xuan-xpu-p20`（**已依 coordinator 指示清掉**，見 §2.5.3；工作樹 `xpu/phase20/snapshot/` 保留以便重新同步）。bot-2 原目錄未動。 |
| **GPU smoke 執行** | 依「一個 process、一個 queue、device pointer only、pinned staging、≤98,304 work-items、VRAM < 2 GiB」規則，用 `icpx -fsycl`（oneAPI 2026.2.1）建置，逐個 binary 跑（一次只一個 GPU 工作）。 |
| **`xpu-elementwise`** | **14 / 14 PASS**：RMSNorm（3 shapes）、SwiGLU（3）、residual（1）、gated residual（1）、QK RMSNorm+RoPE（3）、bf16 GEMM（3）。對照 host reference（`ElementwiseXpu` host-stub，CPU）：relL2 = 0（1 個 case 4.6e-9），maxabs ≤ 9.5e-7，全部 finite。 |
| **`xpu-fusion`** | **7 / 7 PASS**：fused gated residual（1）、fused GEMM+residual（2）、fused MLP SwiGLU（2）、fused down_proj+quant+residual（2）。relL2 = 0（1 個 6.9e-10），全部 finite。 |
| **`xpu-bf16-attn`** | **FAIL（不是 parity FAIL，是 crash）**：第一個 case（S=64,H=2,D=64,causal）host process `SIGSEGV`（dmesg：`smoke_attn segfault ... ip 0x4077b6`）→ exit 139；`xe` 記錄 `Engine reset: engine_class=bcs, guc_id=10`。再跑（`timeout` 觸發 second process）→ 第二次 segfault + `Engine reset ... guc_id=4`。 **依停止條件停手，此 module 無任何 PASS/FAIL 數值。** |
| **未執行** | `xpu-xmx-kernels`、`xpu-sparse-attn`、`xpu-conditioning`（device kernels 已寫並 syntax-check 於 B70，但**沒有在 GPU 上跑**）、`xpu-cross-attn-grounding` / `xpu-qwen3vl-encoder` / `xpu-addguide-*` / `xpu-lora-upscale-sycl-kernels`。 |
| **事故** | 2× `xe ... Engine reset`（BCS，guc_id 10、4），Faulted Address `0x0000c001ff8e0000` / `0x0000c001ffd40000`；`dmesg` 的 `Engine reset` 計數 19 → 21；無 Oops、無 zombie；`uptime` 不變（1 day 1h44）；owner 容器 3 個 healthy；SSH 有反應。 |
| **交付** | 本檔、`xpu/phase20/patches/`（1 patch + README）、`xpu/phase20/snapshot/`、`samples/p20_gpu_smoke/`（logs、scripts、README）。無 commit。 |

---

## 1. 準備 / 建置方式（怎麼重現）

### 1.1 Snapshot

```bash
# cubi（工作樹）:
tar cf /tmp/p20snap.tar -C xpu/phase20/snapshot . && scp -q /tmp/p20snap.tar b70:/tmp/p20snap.tar
# B70:
ssh b70 'rm -rf /tmp/xuan-xpu-p20 && mkdir -p /tmp/xuan-xpu-p20 && cd /tmp/xuan-xpu-p20 && tar xf /tmp/p20snap.tar'
# 或 samples/p20_gpu_smoke/sync_snapshot_p20.sh
```

`xpu/phase20/snapshot/` = phase 19 snapshot（byte-exact）+ 下列**新增/修改**：

| 路徑 | 內容 |
|---|---|
| `xpu-elementwise/src/elementwise_xpu_sycl.cpp` | item-44 elementwise ops 的真 SYCL device kernels（RMSNorm / QK RMSNorm+RoPE / SwiGLU / residual / gated residual / bf16 GEMM）：1 work-item per element、f32 累加、單次 bf16 RNE 輸出（與 host reference 相同 rounding）。**只編進 phase-20 smoke binary**，不進 host test target。 |
| `p20_smoke/smoke_common.hpp` | host 端 bounds / pointer / bytes / work-item 檢查、bf16 bit 工具、deterministic synthetic fill、f32/bf16 error metrics（relL2/maxabs/finite）、計時。 |
| `p20_smoke/smoke_elementwise.cpp` | elementwise GPU smoke：device kernel vs host reference（`ElementwiseXpu` host-stub）。 |
| `p20_smoke/fusion_sycl.cpp` + `p20_smoke/smoke_fusion.cpp` | xpu-fusion 的 device launchers（fused gated residual / GEMM+residual / MLP SwiGLU / down_proj+quant）vs host 參考。 |
| `p20_smoke/smoke_attn.cpp` | xpu-bf16-attn GPU smoke：`launch_attn_bf16_flash_xpu` vs `bf16_flash_reference_f32`。**crash（見 §4）。** |
| `p20_smoke/jm_gemm.hpp` | joint_matrix（XMX）bf16 GEMM 小工具（16x16x16 tile、`joint_matrix_load/mad/store`、epilogue）；**只 syntax-check + link 過，未在 GPU 執行**。 |
| `xpu-bf16-attn/src/xpu_bf16_attn.cpp`（修改） | deviceified `bf16_flash_kernel` + launch：1 work-item per (q-row, head)、每 work-item 自己的 SLM 64×128 bf16 tile、serial online softmax。patch 存 `xpu/phase20/patches/`。**這個 kernel 在 B70 上 segfault → 2 次 engine reset。** |

### 1.2 Build（B70；`samples/p20_gpu_smoke/build_smoke_p20.sh`）

```bash
source /opt/intel/oneapi/setvars.sh
P20=/tmp/xuan-xpu-p20
icpx -fsycl -O3 -std=c++20 -I $P20/xpu-superbuild/common -I $P20/p20_smoke -I $P20/xpu-elementwise/include \
     $P20/p20_smoke/smoke_elementwise.cpp $P20/xpu-elementwise/src/elementwise_xpu_sycl.cpp \
     $P20/xpu-elementwise/src/elementwise_xpu.cpp -o /tmp/p20_smoke_bin/smoke_elementwise
# fusion: + -I $P20/xpu-fusion/include -I $P20/xpu-fusion/src p20_smoke/fusion_sycl.cpp \
#           $P20/xpu-fusion/src/sycl_fusion_kernels.cpp $P20/xpu-fusion/src/xpu_fusion_xpu.cpp
# attn:   + -I $P20/xpu-bf16-attn/include p20_smoke/smoke_attn.cpp $P20/xpu-bf16-attn/src/xpu_bf16_attn.cpp
```

三個 binary 全部 `icpx -fsycl` exit 0（`smoke_elementwise` 292 KB、`smoke_fusion` 377 KB、
`smoke_attn` 160 KB）。注意：`xpu-superbuild/common/sycl/sycl.hpp` 在 `-fsycl` 下
`include_next` 真 oneAPI header 並提供 portable `__hip_bfloat16` struct（`.bits`）；
`<sycl/ext/oneapi/matrix/matrix.hpp>` 是 2026.2 的 joint_matrix API（不是
`experimental/matrix/matrix.hpp`）。

### 1.3 執行（一次一個 GPU 工作；`samples/p20_gpu_smoke/run_smoke_p20.sh`）

每個 binary 跑前/跑後都做：`sudo -n xpu-smi stats -d 0`（GPU Util / Compute / Power /
Memory Used）、`uptime`、`ps -eo stat | grep -c ^Z`、`sudo -n docker ps`（owner 容器
healthy 數）、`sudo -n dmesg | grep -c 'Engine reset'`。只有零心理健康狀態才開始；中止
條件：新 `Engine reset` 或 crash。

---

## 2. 測試矩陣（實際有跑的部分）

量測為 host 側 `Timer`（含 `q.wait()`/event sync，含第一次 launch 的 JIT/queue 啟動成本，
所以第一個 case 是 84–140 ms、其後是 0.01–4 ms 級；**不是**穩態 throughput）。

### 2.1 `xpu-elementwise`（device kernel vs host reference；synthetic bf16）

| op | shape | relL2 | maxabs | finite | 結果 | timing |
|---|---|---|---|---|---|---|
| rmsnorm_bf16 | rows=4 dims=64 | 0.000e+00 | 0.000e+00 | yes | **PASS** | 140.383 ms（首次 launch） |
| rmsnorm_bf16 | rows=16 dims=128 | 0.000e+00 | 0.000e+00 | yes | **PASS** | 0.057 ms |
| rmsnorm_bf16 | rows=32 dims=32 | 0.000e+00 | 0.000e+00 | yes | **PASS** | 0.016 ms |
| swiglu_bf16 | rows=4 ffn=64 | 0.000e+00 | 0.000e+00 | yes | **PASS** | 0.026 ms |
| swiglu_bf16 | rows=16 ffn=128 | 0.000e+00 | 0.000e+00 | yes | **PASS** | 0.011 ms |
| swiglu_bf16 | rows=8 ffn=32 | 0.000e+00 | 0.000e+00 | yes | **PASS** | 0.009 ms |
| residual_add_bf16 | n=1024 | 0.000e+00 | 0.000e+00 | yes | **PASS** | 0.017 ms |
| gated_residual_bf16 | n=1024 | 0.000e+00 | 0.000e+00 | yes | **PASS** | 0.020 ms |
| qk_rmsnorm_rope | S=16 H=4 D=64 rot=32 | 0.000e+00 | 0.000e+00 | yes | **PASS** | 0.091 ms |
| qk_rmsnorm_rope | S=32 H=8 D=128 rot=96 | 4.592e-09 | 9.537e-07 | yes | **PASS** | 0.163 ms |
| qk_rmsnorm_rope | S=8 H=2 D=64 rot=0 | 0.000e+00 | 0.000e+00 | yes | **PASS** | 0.049 ms |
| gemm_bf16_f32acc_bias | M=16 N=32 K=32 | 0.000e+00 | 0.000e+00 | yes | **PASS** | 0.022 ms |
| gemm_bf16_f32acc_bias | M=32 N=64 K=64 | 0.000e+00 | 0.000e+00 | yes | **PASS** | 0.019 ms |
| gemm_bf16_f32acc_bias | M=64 N=64 K=32 | 0.000e+00 | 0.000e+00 | yes | **PASS** | 0.015 ms |

**14 PASS / 0 FAIL**（`logs/smoke_elementwise_output.txt`）。work-items per launch：
最大 4,096（rmsnorm 16×128×... 實際 1 work-item/element → 2048；GEMM 64×64=4096），全部
≤ 98,304；device 端位址由 `sycl::malloc_device` 配置、`h2d` 用 `queue::memcpy`
（synthetic 來源在 host vector，不是 owner weight）；VRAM 峰值 ~415 MiB（`xpu-smi`）。

### 2.2 `xpu-fusion`（device launchers vs host reference；synthetic int8/bf16）

| op | shape | relL2 | maxabs | finite | 結果 | timing |
|---|---|---|---|---|---|---|
| fused_gated_residual | S=16 K=64 segs=3 | 0.000e+00 | 0.000e+00 | yes | **PASS** | 84.417 ms（首次 launch） |
| fused_gemm_residual | M=16 N=32 K=64 | 0.000e+00 | 0.000e+00 | yes | **PASS** | 0.047 ms |
| fused_gemm_residual | M=32 N=64 K=64 | 0.000e+00 | 0.000e+00 | yes | **PASS** | 0.027 ms |
| fused_mlp_swiglu | M=16 hidden=64 ffn=64 | 6.853e-10 | 2.282e-08 | yes | **PASS** | 0.038 ms |
| fused_mlp_swiglu | M=8 hidden=64 ffn=128 | 0.000e+00 | 0.000e+00 | yes | **PASS** | 0.031 ms |
| fused_downproj_quant | M=16 hidden=64 ffn=64 g=64 | 0.000e+00 | 0.000e+00 | yes | **PASS** | 4.115 ms |
| fused_downproj_quant | M=8 hidden=32 ffn=128 g=64 | 0.000e+00 | 0.000e+00 | yes | **PASS** | 0.110 ms |

**7 PASS / 0 FAIL**（`logs/smoke_fusion_output.txt`）。work-items 最大 2,048（GEMM
32×64）；SLM：無（device launcher 用 global memory；`downproj` 的 per-thread `buf[512]`
是 private）。VRAM < 1 GiB。

> 備註：這裡的 device launchers 是**新寫的**（`p20_smoke/fusion_sycl.cpp`），因為
> `xpu-fusion/src/sycl_fusion_kernels.cpp` 的 launchers 是 host reference（`for_each_1d`
> 的 lambda 在 host 端執行、直接解參照 host pointer）。這只證明「fusion 的數學 + SYCL
> 裝置執行沒問題」；原 `sycl_fusion_kernels.cpp` 自身在 `-fsycl` target 裡是否真的會
> 呼叫到 device 仍是 Phase 21 要釐清的設計問題。

### 2.3 `xpu-bf16-attn`（deviceified kernel）

| case | 結果 |
|---|---|
| S=64 H=2 D=64 causal=1 | **crash**（`SIGSEGV`，host process；第二個 process 亦 crash）→ **無 relL2/maxabs 輸出** |
| S=64 H=2 D=64 causal=0 | 未跑 |
| S=128 H=4 D=64 causal=1 | 未跑 |
| S=128 H=4 D=128 causal=0 | 未跑 |
| S=256 H=2 D=128 causal=1 | 未跑 |

### 2.4 未執行的模組

| module | 狀態 |
|---|---|
| `xpu-xmx-kernels`（joint_matrix bf16 GEMM、gemm_convrot_int8_bf16_out、conv1d/conv3d、attention） | 只寫了 `p20_smoke/jm_gemm.hpp`（syntax-check OK；未執行）；原 xmx prototype bodies 是 host reference |
| `xpu-sparse-attn` | device kernels 存在（`launch_sparse_prep_xpu` / `launch_attn_sparse_xpu`）；未寫 driver、未執行 |
| `xpu-conditioning`（condition_proj / patch embed / AdaLN / rmsnorm+mod / QK RoPE） | host reference 存在；device kernel 未寫、未執行 |
| `xpu-cross-attn-grounding`、`xpu-qwen3vl-encoder`、`xpu-addguide-*`、`xpu-lora-upscale-sycl-kernels` | 未執行（可選／Phase 21） |

---

## 2.5 Coordinator 指示後（2026-12-23 10:31 UTC）：靜態分析、清理、最終狀態

Coordinator（藍色大肥魚，透過 orca orchestration status 回覆）指示：**Phase 20 不再跑任何
GPU test**（包括 bf16-attn 重試、sparse-attn / xmx / conditioning）；只做靜態分析與報告；
清理 B70 `/tmp`（保留必要 logs）；comment item 89；B70 保持開機、GPU idle、無 zombie、
容器 healthy；然後 worker_done。以下依照指示執行。

### 2.5.1 事故時間線（UTC；B70 uptime 對照）

| 時間（UTC） | 事件 |
|---|---|
| 18:19（B70 local）= 10:19 UTC | elementwise smoke run（14/14 PASS）；dmesg：無新增（reset count 19） |
| 18:23 = 10:23 UTC | fusion smoke run（7/7 PASS）；dmesg：無新增 |
| 18:24:42 = 10:24:42 UTC | `smoke_attn` 第一次（S=64 H=2 D=64 causal=1）：`smoke_attn[4111621]: segfault at 26848000 ... likely on CPU 2`（exit 139）；`xe 0000:03:00.0 Tile0 GT0 Faulted Address 0x0000c001ff8e0000`；`Engine reset: bcs, guc_id=10`（dmesg 92663.8） |
| 18:24:49–18:24:51 = 10:24:49–51 UTC | `timeout` 觸發第二個 process：`smoke_attn[4112932]: segfault at 2b29b010 ... ip 0x4079e0`；`Faulted Address 0x0000c001ffd40000`；`Engine reset: bcs, guc_id=4`（dmesg 92691.06） |
| 10:25 UTC | 立即停手；escalation 送 coordinator；此後**未再執行任何 GPU 工作** |
| 10:31 UTC | coordinator 指示：不再跑 GPU test、只做靜態分析/報告/清理 |
| 10:31–10:33 UTC | 靜態分析（本節 §2.5.3）、清理 B70 `/tmp`、存 safety logs、更新本報告 |

### 2.5.2 靜態檢視：bf16-attn 新 kernel 可能的原因（未在 GPU 驗證）

我 review 了自己 phase-20 寫的 `bf16_flash_kernel`（`xpu/phase20/patches/p20_xpu-bf16-attn_src_xpu_bf16_attn.cpp.patch`），
列出嫌疑（依可能性排序）：

1. **SLM 配置/容量**：兩個 `local_accessor<__hip_bfloat16,2>`（`range<2>(64,128)`）
   = 32 KiB/工作群組；launch `nd_range<1>(gws=S*H, lws=64)`。oneAPI 預設的 B70 SLM
   上限可能 < 32 KiB，或未設定 `max_work_group_size` property → kernel launch 失敗/裝置
   存取 fault。**第一個 case 就是 S=64,H=2（gws=128, lws=64）→ 只 2 個工作群組**，若 SLM
   太大即可能只在 launch/SLM allocation 就能 faulted。**
2. **SLM index**：kernel 內為每個 work-item 寫 `smem_k[r][dd]` 時 `r < klen <= block_kv (64)`、
   `dd < D <= 128`，靜態 bounds OK；但 `block_kv` 傳進 kernel 可能小於 64、`k0+r < S` 保證，
   尚無明顯 OOB；若 D=128 正好是上限，也無越界。
3. **Private array spill**：`float o[128]` + `int32_t mindex[128]`（每個 work-item 1,024 B
   private）在 Xe2 上可能 spill 到 global scratch；若 compiler 排程不佳，可能造成大
   private 配置 → context 建立失敗/segfault。**原 kernel 用 `float acc[128]` 也有一樣風險。**
4. **`output_f16` 路徑**：本 case 走 `output_f16=false`，應無關。
5. **`launch_attn_bf16_flash_xpu` 的 event/`.wait_and_throw()` + host reference**：
   host 端 `dmesg` 顯示 crash 在 `bf16_flash_reference_f32`（CPU 參考）所在的靜態
   函式內（ip 0x4077b6 / 0x4079e0），不是 kernel 內；代表**host 端在參考計算時就
   segfault 了**，而 GPU 的 fault 是同一時間的引擎 reset（BCS）。**另做 CPU-only 驗證
   （g++，不碰 GPU）**：用同一組 S=64,H=2,D=64 合成資料跑同一個參考數學，結果
   `ref_only ok sum=6.482669 n=8192`、無 crash ⇒ 參考 math 本身沒問題；crash 更可能
   指向 kernel launch/SLM 配置導致 device fault、進而讓 host 端在等待/存取時 segfault。
   **仍需在 GPU 上驗證，切勿直接重試。**

**Phase 21 修法建議（先 CPU 端 review，再極小 shape）**：
- 先廢掉兩個 `local_accessor`（改 pure global read、或 `local_accessor<bf16,1>` 小 tile
  ≤ 8 KiB），並在 kernel 加 `reqd_work_group_size(64,1,1)`、把 `lws` 改 32/64 進行
  `max_work_group_size` 檢查；**先跑 S=16, H=1, D=32（gws=16）**，任一個 engine reset
  立即停。
- 把 `float o[128]` / `int32_t mindex[128]` 改成 `D <= 64` 的私有小 array（或先只支援 D=64），避免 1 KiB 級的 private spill。
- host 端：`run_smoke_p20.sh` 的 `timeout 120` 在 crash 後仍重啟 process；下次先把
  `timeout --kill-after` 與只跑單一 case 的 driver 分開，避免一次 crash 觸發第二次 reset。
- 逐項 debug 順序：CPU-only 先跑 host reference（`bf16_flash_reference_f32`）確認無問題
  → 只 launch kernel（不跑 host reference）→ 只跑 host reference（不 launch）→ 兩者都
  跑；當前 crash 發生在 host 端，先把兩者分離最要緊。

### 2.5.3 B70 `/tmp` 清理（依 coordinator 指示）

已刪除（本階段建立的 scratch）：
- `/tmp/xuan-xpu-p20/`（4.1 MB snapshot 工作目錄）
- `/tmp/smoke_attn`、`/tmp/smoke_elementwise`、`/tmp/smoke_fusion`（binaries）
- `/tmp/p20snap.tar`、`/tmp/p20snap2.tar`、`/tmp/p20snap3.tar`（snapshot tarballs）
- `/tmp/jm_probe.cpp`、`/tmp/jm2.cpp`、`/tmp/jm3.cpp`、`/tmp/jm4.cpp`、`/tmp/jm5.cpp`、
  `/tmp/t_jm.cpp`、`/tmp/t_wmma.cpp`、`/tmp/t_el.o`、`/tmp/t_bf16.o`（API probe / 語法
  檢查用暫存）
- `/tmp/fb.log`、`/tmp/ab.log`

**保留**（必要 logs）：`/tmp/p20_el.log`、`/tmp/p20_fusion.log`、`/tmp/p20_attn.log`。
其他 phase 16–19 的 `/tmp/p18_*`、`/tmp/p20_*` 的舊檔（如 `ctest_old.txt`、
`p18_host_tests*.txt`、`xpu_pipeline_test_*`）**沒有動**（不屬本階段清理範圍）；`/tmp/xuan-xpu-p19`
與 `/tmp/xuan-xpu-p18-clean` 也保留（Phase 18/19 交付）。

工作樹端：`/tmp/p20snap*.tar`、`/tmp/jm5.cpp`、`/tmp/p20_capture.txt`、`/tmp/p20_safety_*.txt`、
`/tmp/sync_snap.sh` 已刪；`xpu/phase20/snapshot/` 保留供重新同步（`scripts/sync_snapshot_p20.sh`）。

### 2.5.4 最終 B70 狀態（2026-12-23 10:31 UTC；`samples/p20_gpu_smoke/logs/b70_safety_final.txt`）

- `uptime`：1 day 1h51（**自 18:23 前後起未 reboot**；load 0.3）
- `xpu-smi stats -d 0`：GPU Utilization 0%、Compute 0%、Power ~59–60 W、Memory Used
  228–415 MiB（idle 最低 228）、Health N/A
- `ps -eo stat | grep -c ^Z` = 0
- `sudo -n docker ps`：open-webui healthy、artex-postgres-1 healthy、
  artex-docker-socket-proxy-1 healthy；artex-artex-1 / artex-artex-gateway-1 / juice-shop
  running（與本階段前一致）
- `dmesg`：`Engine reset` 計數 **21**（phase 19 結束時 19；本階段 +2 = 92663.8 / 92691.06），
  無 Oops、無新增之外的錯誤；`ss -ltn` 18 條
- `smoke_attn` crash 的 dmesg 行（92662.7 / 92689.9）與兩次 Faulted Address 已存入
  `samples/p20_gpu_smoke/logs/smoke_attn_crash.txt` 與 `b70_safety_final.txt`
- SSH 有反應；無 zombie；owner 容器 healthy；**沒有** reboot / poweroff / `xpu-smi reset` /
  容器重啟。

### 2.5.4b item 89 comment

試過 `orca bot item comment 89 --text-file ...`（含 `--id`、`--bot` 等變體）都回
`Only a bot writes items, from one of its own chats`：worker 不是 bot（item 89 屬
`bot:藍色大肥魚` / Home chat），無法直接 comment。已把要貼的內容（= 本報告 §0/§2.5 的
摘要）交給 coordinator；由 bot/owner 端 comment。

### 2.5.5 停止決定

- **不再跑任何 GPU test**，直到：bf16-attn kernel 的 SLM/launch（§2.5.2）修好 +
  CPU-only 先確認 host reference 無問題 + 極小 shape（S=16,H=1,D=32）先跑、單一 process、
  前後 `xpu-smi` / `dmesg Engine reset count` / zombie 檢查（`run_smoke_p20.sh` 已封裝）。
- 之後 Phase 21 優先順序：bf16-attn 修正 → sparse-attn（先審 SLM/三 accessor）→
  xmx joint_matrix（`jm_gemm.hpp` 先跑）→ conditioning → 真 weights/gold parity。

---

## 3. 安全檢查紀錄

- 跑前（兩次跑之前都確認）：`sudo -n docker ps` → open-webui healthy、artex-postgres
  healthy、artex-docker-socket-proxy healthy（其餘 artex/juice-shop 為 running）；
  `ss -ltn` 正常；`sudo -n xpu-smi stats -d 0` GPU Utilization 0%、Power ~59 W、
  Memory Used 415 MiB（閒置 baseline 228–415）；`ps -eo stat | grep -c ^Z` = 0；
  `uptime` 1 day 1h39（沒 reboot）。
- elementwise 跑後：GPU Util 0%、Memory Used 415 MiB、無新 dmesg 錯誤、無新 reset。
- fusion 跑後：同上（Memory Used 415 MiB）。
- **attn crash 後**：GPU Util 0%、Power 58–61 W、Memory Used 228–415 MiB（`xpu-smi`
  自己會 show min/max）；`uptime` 1 day 1h44（連續）；zombie 0；owner 容器仍 healthy；
  `dmesg` 的 `Engine reset` 計數 **19 → 21**；SSH 有反應；無 Oops。
- 沒有 call `xpu-smi reset`、沒有 poweroff/reboot、沒有停/重啟 owner 容器、沒有動
  `~/h3-intel` / owner venv / 系統套件、沒有 commit。

---

## 4. 事故 / 停止條件（bf16-attn）

第一個 GPU smoke case（S=64、H=2、D=64、causal=1）時：

```
[92662.739383] smoke_attn[4111621]: segfault at 26848000 ip 00000000004077b6 sp 00007ffffd33fd40 error 4 in smoke_attn[77b6,403000+15000] likely on CPU 2 (core 4, socket 0)
[92663.816288] xe 0000:03:00.0: [drm] Tile0: GT0: Fault response: Unsuccessful -ENOENT
                Faulted Address: 0x0000c001ff8e0000  (EngineClass: 3 bcs)
[92663.816650] xe 0000:03:00.0: [drm] Tile0: GT0: Engine reset: engine_class=bcs, logical_mask: 0x1, guc_id=10, state=0x289
```

`timeout` 下一個 process 再 crash 一次、第二次 reset：

```
[92689.988048] smoke_attn[4112932]: segfault at 2b29b010 ip 00000000004079e0 ... likely on CPU 2
                Faulted Address: 0x0000c001ffd40000 (bcs)
[92691.061989] xe 0000:03:00.0: [drm] Tile0: GT0: Engine reset: engine_class=bcs, logical_mask: 0x1, guc_id=4, state=0x289
```

- **這不是 xe reset 以外的系統事故**：無 Oops、無 zombie、SSH 正常、container 全 healthy。
- **依停止條件停手**：此後沒有再執行任何 GPU 工作（`smoke_attn` 不重跑；xmx / sparse-attn
  / conditioning 不開始），也不在 GPU 上反覆試。
- 我已向 coordinator 送達 **escalation**（`Blocked: bf16-attn GPU smoke triggered xe
  engine reset (2x) — GPU jobs halted`）。
- 停止後 B70 狀態：`uptime` = 1 day 1h45、GPU Util 0%、Health N/A、owner 3 healthy、
  zombie 0、`Engine reset` 計數 21。

**最可能的原因（假設，未在 GPU 上驗證）**：新 `bf16_flash_kernel` 用兩個
`local_accessor<__hip_bfloat16, 2>`（`range<2>(64,128)` 各 16 KiB → SLM 32 KiB/工作群組），
launch 為 `nd_range<1>(gws=S*H, lws=64)`；在 B70 上這組 SLM/launch 配置可能超出
硬體限制或產生 OOB（faulted address 在 tile 0 的 GT0，屬 BCS copy engine reset）。
另一嫌疑是 kernel 內 `float o[128]` / `int32_t mindex[128]` 的 private array（可能
spill）與 SLM index 的結合。**沒有在 GPU 上驗證過；下次要先把 kernel 改成無 SLM、
單 work-item per (s,h)、純 global read（或 max_work_group_size 較小的 lws=32）再試。**

**這也說明**：Phase 19 的「host-stub」路徑完全沒有執行過這些 device kernels；第一個
真的在 B70 上跑的 attention kernel 就 crash，代表 Phase 20/21 需要先個別驗證每個
device kernel 的 launch/SLM 配置，而不是直接跑 parity。

---

## 5. 修正 patch（如有）

| patch（`xpu/phase20/patches/`） | 說明 |
|---|---|
| `p20_xpu-bf16-attn_src_xpu_bf16_attn.cpp.patch` | 把原 sub-group-strided `bf16_flash_kernel`（從未跑過；有 per-lane online-state diverge + `reduce_over_group` 在非完整 subgroup 上）改成 device-clean 的 scalar kernel（1 work-item per (q-row,head)、serial online softmax、SLM 64×128 bf16 tile、`gws=S*H`）。**此 kernel 在 B70 上 segfault → 2 次 engine reset；未驗證正確性。** |
| （無） | elementwise/fusion 的 device kernels 是**新增檔案**（不是對既有檔案的修正），列在 `xpu/phase20/snapshot/` 與 `patches/README.md`。 |

`xpu/phase20/patches/README.md` 有更多細節（新檔案清單、joint_matrix API 備註、
為何原 `xpu-xmx-kernels` / `xpu-conditioning` bodies 是 host reference）。

---

## 6. 為什麼有些模組「沒有 device kernel 可跑」

Phase 19 的 59 個 target 大部分是 **host-stub**：在 `-fsycl` 下也能編，但 launcher 的
`q.submit(...)` 內部 lambda 在 host 端直接執行、或整個 wrapper 是 CPU 迴圈（沒有
`queue::submit` / `parallel_for`）。只有下面這些 module 的 sources 真的有 device kernel
提交（grep `parallel_for|q.submit`）：
`xpu-bf16-attn`、`xpu-sparse-attn`、`xpu-fusion`（launchers 是 `for_each_1d`，但仍在
host 端執行 lambda——與其 xpu-superbuild host-stub 相同）、`xpu-cross-attn-grounding`、
`xpu-longctx`、`xpu-qwen3vl-encoder`、`xpu-av-vd`、`xpu-audio-vae-encode`、
`xpu-video-vae-encode`、`xpu-addguide-multiref`。`xpu-elementwise`、`xpu-conditioning`、
`xpu-xmx-kernels`、`xpu-conditioning-elementwise-sycl-kernels`、`xpu-addguide-reinject-*`、
`xpu-lora-upscale-*` 的 bodies 是 **host reference**（`queue& /*q*/` 未使用），所以本
階段為 `xpu-elementwise` 寫了 device kernels（`elementwise_xpu_sycl.cpp`），其餘先不做。

---

## 7. 下一步（Phase 21 建議）

1. **先清掉 bf16-attn 的 crash 原因**（兩個方向，皆需在 B70 上小步驗證）：
   - a) 移除 `local_accessor`（改成 global-memory-only 或 `local_accessor<bf16,1>` 較小
     tile），lws 改 32/64 並檢查 `max_work_group_size`；先跑 S=16,H=1,D=32 的最小 case，
     跑前後看 dmesg reset count。
   - b) 或者把 bf16-attn 的 device kernel 先寫成「1 work-item = 1 output element」（不需
     SLM、no private array spill），與 host reference 對齊後，再漸進把 SLM/tile 加回來。
   - **在修好之前，xpu-bf16-attn 的 GPU parity 視為未通過**；`xpu-sparse-attn` 不要先跑
     （它也有大量 SLM：`smem_q/smem_k/smem_cand`）。
2. **`xpu-xmx-kernels`**：`jm_gemm.hpp` 的 joint_matrix 16x16x16 bf16 GEMM（M,N,K <= 64,
   multiples of 16）先單獨在 GPU 上跑 vs host reference（含 dtype/scale/bias），再擴到
   `gemm_convrot_int8_bf16_out`（int8 權重 + ConvRot activation）與 `gemm_int8_bf16_out`；
   conv1d/conv3d/snake_attn/attention 的 oneDNN-backed bodies 目前是 host reference，
   要先有真的 dnnl primitive 才能做 GPU parity。可能的話先確認 XMX joint_matrix 在 B70
   （Xe2）支援的 `(M,N,K)` tile 與 `layout::dynamic` usage。
3. **`xpu-conditioning`**：照 `xpu-elementwise` 的方式寫 device kernels（condition_proj
   是純 bf16 GEMM+bias；patch embed / AdaLN GEMV / RMSNorm+mod / QK RoPE 為 scalar
   elementwise），對照 host reference。
4. **`xpu-sparse-attn`**：先確認 SLM 大小與 launch（`nd_range<3>` + 三個
   `local_accessor`）；topk 1.0 → dense 對近、topk 0.5 → 稀疏行為；需要 dense reference
   （cross-attn 的 host 參考或自己寫的 host SDPA）。
5. **真 weights / gold parity**：照原順序，`xpu-lora-upscale` Stage C 真權重、
   video/audio VAE 真權重、DiT int8 ConvRot gold（Phase 6 gold ref 形狀）。Stage C 的
   `upscaler_3d_kernels.cpp` 仍是 skeleton reference，要先照 xuan 對齊。
6. **安全 gate**：每個新的 GPU kernel 先跑最小 shape、前後 `xpu-smi` / `dmesg Engine
   reset count` / zombie 檢查（`run_smoke_p20.sh` 已封裝），一個 engine reset 就停手並
   回報；不要在同一個 kernel 上反覆盲試。

---

## 8. 交付清單

| 路徑 | 內容 |
|---|---|
| `XPU_PORT_PHASE20.md` | 本報告 |
| `xpu/phase20/patches/p20_xpu-bf16-attn_src_xpu_bf16_attn.cpp.patch` + `README.md` | deviceified bf16-attn kernel（crash 的 patch）+ 新檔案/API 說明 |
| `xpu/phase20/snapshot/` | phase19 snapshot + 新 smoke sources + `xpu-elementwise/src/elementwise_xpu_sycl.cpp` + modified `xpu-bf16-attn` |
| `samples/p20_gpu_smoke/logs/smoke_elementwise_output.txt` | 14/14 PASS 輸出 |
| `samples/p20_gpu_smoke/logs/smoke_fusion_output.txt` | 7/7 PASS 輸出 |
| `samples/p20_gpu_smoke/logs/smoke_attn_crash.txt` | attn crash + xe reset dmesg |
| `samples/p20_gpu_smoke/{sync_snapshot_p20.sh,build_smoke_p20.sh,run_smoke_p20.sh,README.md}` | 重現腳本 |
| B70 `/tmp/xuan-xpu-p20` | **已清理**（依 coordinator 指示，§2.5.3）；工作樹 `xpu/phase20/snapshot/` = 唯一 snapshot 來源 |
| B70 `/tmp/smoke_elementwise`、`/tmp/smoke_fusion`、`/tmp/smoke_attn` | 已建置的 smoke binaries——**已清理**（§2.5.3）；要重跑先用 `build_smoke_p20.sh` 重建，且 `/tmp/smoke_attn` 不要在修好 crash 前重跑 |
| B70 `/tmp/p20_el.log`、`/tmp/p20_fusion.log`、`/tmp/p20_attn.log` | 原始 log |

**沒有 commit。** bot-2 原目錄未動。
