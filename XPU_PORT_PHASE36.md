# XPU 第三十六階段：Qwen3-VL TE 效能分析、real mmap 與 XMX/oneDNN 快路評估（item 114）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）· B70 全程開機（uptime 連續 1 day 14:xx，沒有 reboot/poweroff）
前置：`XPU_PORT_PHASE35.md`（sparse perf3 驗證，維持 Phase 30 R2）、`XPU_PORT_PHASE26.md`
（Qwen3-VL TE 真 weights 小 seq parity：S=7/16/30 relL2 7.845e-6/3.703e-6/1.337e-6、
VRAM peak 24.93 GiB、gold-faithful fp32 路徑、patch `p26_qwen3vl_encoder_gold_faithful.patch`）。

**本階段一句話**：先做 boss 要求的 profile：GEMM 占 encode 的 **85.7%**（S=7：gemm 2.966 s /
3.464 s；swiglu 8.2%、rmsnorm 3.6%、rotate 2.3%、attn/rope/resid ≤0.2%）；把
`SafetensorsView` 從「整檔讀入 std::vector」改成 **read-only mmap（fallback pread）**——
probe 從 21.8 s → **0.002–0.006 s**、host RSS peak 從 **26.5 GB → 8.6 MB**、payload
hash 逐位 MATCH、S=7 encode 輸出**逐位相同**於 baseline；再接了一個**保 parity 的 GEMM
ILP 快路**（gold-faithful fp32 語意不變），S=7 **3.47 s → 1.28 s（2.7×）**、S=16 6.56→2.04 s
（3.2×）、S=30 11.44→3.42 s（3.3×）、S=512 68.9 s、S=1024 179 s（全部 finite、relL2
7.4e-6/4.7e-6/2.1e-6 vs gold，≪ 5e-3 目標；VRAM peak 25.06/25.49 GiB < 28）。
**XMX（joint_matrix int8）沒有接成功**：B70 的 int8 joint_matrix 是 `uint8/sint8 ×
uint8/sint8 → sint32`、**M≤8 / N=16 / K=32**（查詢回傳），我用 16×64 的 `sint32`
accumulator 觸發 device-side `joint_matrix ... not supported` 例外 → **bcs engine reset
26→27**（事故已停手靜態分析；後續只用已驗 scalar/ILP 路徑，reset 維持 27）。
`xpu-xmx-kernels` 本身是 host reference stub（沒實作），oneDNN joint_matrix 未接。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **snapshot / patch** | 起點 = Phase 26 gold-faithful 樹（`xpu/phase26/work/xpu-qwen3vl-encoder`）。B70 `/tmp/xuan-xpu-p36/work/xpu-qwen3vl-encoder` 初始 md5 與 phase26 相同（phase 26 patch 已套，無需重套，記於 §1）。工作副本改在 `xpu/phase36/work/xpu-qwen3vl-encoder/`；patch `xpu/phase36/patches/p36_te_mmap_and_gemm_ilp.patch`（4 檔 682 行；`git apply --check -p1` 對 phase26 樹 APPLY_OK；套後與 phase36 樹 byte-exact；見 `patches/README.md`）。沒有動 bot-2、沒有 commit。B70 `/tmp/xuan-xpu-p36`（~50 MB，含 bins/logs/work/data）**保留**供核對（§7 有清理指令）。 |
| **建置** | B70 oneAPI 2026.2.1 `icpx -fsycl -O3 -std=c++20` 與 superbuild `common/sycl/sycl.hpp` guard：`bins/te_parity_p36` rc 0。host target（stub）以 g++ 13.3 `-O2 -std=c++20 -I hoststub` rc 0（stub = `snap/xpu-superbuild/common/sycl/sycl.hpp`）。 |
| **Phase 26 parity 無 regression** | S=7 baseline（純 phase26 源）relL2 **8.333e-6**、maxabs 0.1318（= Phase 26 final rerun 的同一數字，逐位）；mmap 後 S=7 輸出**逐位相同**（`cmp`）。 |
| **profile 分解（S=7，TE_PROFILE=1，q.wait per op）** | gemm **2.966 s（350 calls，85.7%）**、swiglu 0.285 s（8.2%）、rmsnorm 0.126 s（3.6%）、rotate 0.079 s（2.3%）、attn 0.006 s、rope_qk 0.003 s、resid 0.001 s、embed 0.003 s；sum 3.464 s = encode total 3.47 s（overhead ~0.01 s；那次 print 的 total 欄位有 bug 已修）。**GEMM 是瓶頸**（scalar fp32×int8，每 output 1 work-item；69 GFLOP/s = 峰值 ~3%）。 |
| **相對於 6.6–11.4 s 的來源** | (a) 6.6–11.4 s = Phase 26 的 scalar gold-faithful encode（S=7 10.24 s 那次是首次/冷；steady 3.46–3.47 s；S=16 6.56 s、S=30 11.44 s）。本階段 steady baseline 3.47 s（S=7）。**probe/parse**：原 15–22 s（整檔 read + std::vector，host RSS peak 26.5 GB）；**stage/upload**：原 16.9 s（cold）→ 2.1–2.5 s（warm，mmap 之後）；**compute**：gemm 85.7%。 |
| **real mmap** | `SafetensorsView::open()` 只 `pread` 8-byte length + JSON header（真檔 header 181,104 B），payload 以唯讀 `mmap(PROT_READ, MAP_PRIVATE|MAP_NORESERVE)` view（lazy）；fallback=`pread`（`TE_NO_MMAP=1` 可強制測）。bounds 檢查：`off0<=off1<=fsize-data_base_off` 且 `nbytes<=fsize-data_base_off-off0`（檔尾越界 fail）；`copy_tensor` 二次守衛。**結果**：probe **21.8 s → 0.006 s（mmap）**；host RSS peak **26.5 GB → 61 MB（mmap；bins+16MB data 的 hwm）/ 8.6 MB（純 probe 測試）**；payload spot-check（q_proj.weight 41.9 MB、o_proj.weight_scale 20 KB）FNV-64 **MATCH**；**pread fallback 也 MATCH**（RSS peak 45 MB）；S=7 輸出**逐位相同**於 baseline（relL2 8.333e-6）。 |
| **GEMM 快路（保 parity）** | `launch_gemm_f32_i8w_ilp`（1 output/work-item，4 個 partial accumulators、K 4-way unroll）→ **S=7 3.47→1.28 s（2.7×）**、**S=16 2.04 s（Phase 26 6.56→3.2×）**、**S=30 3.42 s（11.44→3.3×）**；relL2 vs gold **7.403e-6（S7）/4.736e-6（S16）/2.084e-6（S30）**（≤5e-3，也比 scalar 的 8.333e-6/3.703e-6/1.337e-6 同級）；maxabs 0.118/0.0732/0.0303；**determinism**：同版重跑 bit-identical；mode 選項：`TE_GEMM_MODE=ilp|vec|ilp2|coal|scalar`（預設 scalar）。另有 `vec`（4 欄/work-item、bit-identical 於 scalar、1.36 s）、`ilp2`（1.30 s）、`coal`（k-chunk+atomic、11.21 s，較慢）。 |
| **XMX / oneDNN 評估** | 查詢 B70 matrix_combinations（`ext::oneapi::experimental::info::device::matrix_combinations`）：**int8 組合只有 uint8/sint8 × uint8/sint8 → sint32，N=16、K=32、max M=8**（m=0→16? 實為 combo 的 msize/max_msize 語意：`n=16 k=32 max m=8`）；bf16 組合 `16×16×16 .. 32×64×32`、fp16 同。我寫的 `xm‌x_i8_probe.cpp` 用 **16×64×32 sint8×sint8→int32（sint32）** → device-side `sycl::exception: joint_matrix with parameters matrix_type::sint32, use::accumulator, Rows=16, Cols=64 is not supported on this device` → kernel abort → **xe bcs engine reset（26→27）**（詳 §5）；已停手靜態分析，未再接 XMX。**`xpu-xmx-kernels` 是 host-reference stub**（`gemm_convrot_int8_bf16_out` 等只是 scalar reference、SYCL body 是 stub；Phase 24 snapshot）→ 即使接也只是 host 參考；oneDNN 也未用。**下一階段**用 `M≤8,N=16,K=32` sint8 tile 或 bf16 joint_matrix（但 bf16 會改活化精度、需重看 relL2）、或 oneDNN matmul。 |
| **長 seq sanity** | **S=512**（max-seq 512）：**68.89 s**（134.5 ms/token）、finite=yes、**VRAM peak 25,658 MiB = 25.06 GiB**、reset 27→27；**S=1024**（max-seq 1024）：**179.32 s**（175.1 ms/token）、finite=yes、**VRAM peak 25.49 GiB**、reset 27→27。S=512/1024 沒有 gold，只驗 finite/VRAM/時間/安全。**沒有跑 S=6144**。 |
| **VRAM** | S=16 ILP peak **24.80 GiB**（原 Phase 26 24.93 GiB）；S=512 25.06 GiB；S=1024 25.49 GiB；全部 < 28 GiB（plan(256)=24.321 GiB、plan(1024)=24.686 GiB、plan(6144)=27.115 GiB，皆不變）。 |
| **事故 / 停止** | **1 次 xe bcs engine reset（26→27）**：`xmx_i8_probe`（uint8×uint8 joint_matrix，16×64×32 sint32 acc）在 2026-12-24 07:31:06（log 07:31:12）；fault addr 0x0000c001ff8e0000、FaultLevel 4、Fault response -ENOENT；原因：**device-side `throw exception(joint_matrix ... not supported)`**（組合不在支援清單；見 §5 靜態分析）。**立即停手**：之後沒有再跑 XMX；GPU 回 idle 0% / 228 MiB、zombie 0、healthy 3、Oops 6→6（無新 Oops）；reset 26→27 後所有 gated run 皆 reset 27→27。事故後第一輪（07:35–07:38）有 ~6 分鐘的效能退化（8.18–11.21 s，07:39 之後恢復 1.28–1.36 s）——記錄為 reset 後 driver 回復期的觀察，不是 kernel 行為。 |
| **B70 狀態（結束）** | uptime 連續（無 reboot）；GPU 0% / 228 MiB idle；reset **27**（+1）、Oops **6**（無新）、zombie **0**、healthy **3**、owner 容器 healthy、SSH 正常。`/tmp/xuan-xpu-p36` **保留**（~50 MB）。沒有改 owner venv / `~/h3-intel` / 系統套件；沒有停/重啟容器；沒有 F16；沒有 commit。 |
| **交付物** | `XPU_PORT_PHASE36.md`（本檔）、`xpu/phase36/work/xpu-qwen3vl-encoder/`（phase36 樹）、`xpu/phase36/patches/{p36_te_mmap_and_gemm_ilp.patch,README.md}`、`samples/p36_te_perf/{scripts/,logs/b70/,results/}`。 |

---

## 1. 快照、來源與 patch

- 起點：`xpu/phase26/work/xpu-qwen3vl-encoder`（Phase 26 gold-faithful 樹）→ scp 到 B70
  `/tmp/xuan-xpu-p36/work/xpu-qwen3vl-encoder`。初始 `md5sum` 與 `xpu/phase26/work/...`
  相同（src 3 檔 + include 1 檔），**phase 26 patch 已套用**，無需重套。
- 另有 `snap/xpu-superbuild`（含 `common/sycl/sycl.hpp` guard 與 `common/sys_compat.hpp`,
  superbuild 的 `CMakeLists`/`cmake`/`modules`/`scripts/phase19_setup_shim.sh`）與
  `snap/xpu-xmx-kernels`（Phase 24/26 snapshot 的 host-reference stub，用來確認 xmx 狀態）。
- `hoststub/sycl/sycl.hpp` = copy of `snap/xpu-superbuild/common/sycl/sycl.hpp`，給
  g++ host build 用（不要 `-I .../common`，否則 g++ 會把 stub 當真 header）。
- patch：`xpu/phase36/patches/p36_te_mmap_and_gemm_ilp.patch`
  - 相對 `xpu/phase26/work/xpu-qwen3vl-encoder/`；`git apply --check -p1` → APPLY_OK；
  - 套後 `diff -rq` 與 `xpu/phase36/work/xpu-qwen3vl-encoder/` → BYTE-EXACT。
  - 4 檔：`include/qwen3vl_encoder_xpu.hpp`、`src/qwen3vl_encoder_xpu.cpp`、
    `src/sycl_kernels.hpp`、`src/sycl_kernels.cpp`。內容見 `patches/README.md`。
- B70：`/tmp/xuan-xpu-p36/{work,bins,scripts,logs,data,hostbuild,hoststub,patches,snap}`（~50 MB）**保留**。

---

## 2. 建置、驗證（CPU / host）

### 2.1 建置（B70）

```bash
source /opt/intel/oneapi/setvars.sh                       # oneAPI 2026.2.1
cd /tmp/xuan-xpu-p36
# SYCL (real): superbuild common guard + real oneAPI headers
icpx -fsycl -O3 -std=c++20 -I snap/xpu-superbuild/common \
     -I work/xpu-qwen3vl-encoder/include -I work/xpu-qwen3vl-encoder/src \
     scripts/te_parity_p26.cpp work/.../src/qwen3vl_encoder_xpu.cpp \
     work/.../src/sycl_kernels.cpp -o bins/te_parity_p36               # rc 0
# host (stub, g++ 13.3)
g++ -O2 -std=c++20 -I hoststub -I work/xpu-qwen3vl-encoder/include \
    -I work/xpu-qwen3vl-encoder/src -c work/.../src/qwen3vl_encoder_xpu.cpp   # rc 0
g++ -O2 -std=c++20 -I hoststub ... -c work/.../src/sycl_kernels.cpp            # rc 0
```

（注意：g++ 不能編 `te_parity_p26.cpp`（driver 用真 `sycl::property::queue::in_order`、
`info::device::global_mem_size`），所以 host build 只確認模組的兩個 translation unit；
driver 只在 B70 用 icpx 編。）

### 2.2 CPU-only mmap 驗證（`probe_mmap_test` + `rss_probe`）

| 測試 | 指令 | 結果 |
|---|---|---|
| mmap probe | `TE_SPOT=... ./bins/probe_mmap_test <te.safetensors>` | **probe ok=1 time=0.006 s mmap_used=1**；rss before 3.5 MB → after 4.3 MB（hwm 6.3 MB）；hwm 61 MB（含 spot 讀 41.9 MB tensor） |
| spot hash | q_proj.weight (41,943,040 B) | fnv-64 **7bcd595cc763e00d** = Python 獨立 pread → **MATCH**；time 0.025 s |
| spot hash | layers.25.o_proj.weight_scale (20,480 B) | fnv **22a1621a48cc728b** = Python → **MATCH** |
| pread fallback | `TE_NO_MMAP=1 …` | **mmap_used=0**，probe same 0.002 s、RSS peak 45 MB（hwm 45,064 kB）；兩 hash **MATCH** |
| 原始碼 | `samples/p36_te_perf/scripts/probe_mmap_test.cpp`（含 `TE_SPOT` env） | — |

`probe_mmap_test` 用模組新增的 `Qwen3VLEncoderXpu::read_tensor_bytes(key, out)`（走同一個
mmap/pread view）做 hash；焦點欄位 `mmap_used()`。

### 2.3 Phase 26 parity 回歸（S=7）

| run | 指令 | 結果 |
|---|---|---|
| baseline（純 phase26 源，未 mmap） | `run_gated_p36.sh p36_base_s7 … --max-seq 256` | relL2 **8.333e-6**、maxabs 0.1318、corr 0.99999999999987、finite；encode **3.47 s**；stage 16.9 s（probe 21.8 s） |
| mmap 後 | `… p36_mmap_s7 …` | 輸出 **`cmp` 與 baseline 逐位相同**；relL2 8.333e-6；probe 0.6 s、stage 25.8 s（首次 cold）、encode 10.36 s（cold） |
| mmap 重跑（warm） | `… p36_mmap_s7_rerun …` | stage **2.3 s**（probe 0.1 s）、encode **3.46 s**；輸出 bit-identical |
| post-reset sanity | `… p36_postreset_s7 …` | encode 3.49 s、finite、bit-identical、reset 27→27 |

**結論**：Phase 26 gold-faithful parity（relL2 8.333e-6）沒有 regression；
mmap 後輸出與 baseline 逐位相同。

---

## 3. profile 分解（`TE_PROFILE=1`）

`encode()` 新增 `TE_PROFILE=1`（env）：每個 op 後 `q.wait()`、以 steady_clock 累加 bucket
時間、結束 print 到 stderr。S=7、layer 50、steady（第 2 次）結果：

| bucket | calls | 時間 (s) | 佔比 |
|---|---|---:|---:|
| **gemm** (`launch_gemm_f32_i8w`) | 350 (7/層) | **2.966** | **85.7%** |
| swiglu+ConvRot | 50 | 0.285 | 8.2% |
| rmsnorm+ConvRot (in) | 100 | 0.126 | 3.6% |
| convrot rotate (o_proj) | 50 | 0.079 | 2.3% |
| attn (fp32 scalar) | 50 | 0.006 | 0.2% |
| rope_qk | 50 | 0.003 | 0.1% |
| resid | 100 | 0.001 | 0.0% |
| embed | 1 | 0.003 | 0.1% |
| cos/sin | 1 | 0.000 | 0.0% |
| **sum/encode total** | | **3.464 / 3.47** | |

- **GEMM 是唯一的大頭**（85.7%）；次之 SwiGLU 8.2%（也是 elementwise + ConvRot Hadamard
  的 scalar 迴圈，每列 1 work-item）。
- 6.6–11.4 s 的來源：Phase 26 的 scalar gold-faithful 路徑（steady 3.46–3.47 s @S=7；
  那次 10.24 s 是首次 cold + 有 stage），S=16 6.56 s、S=30 11.44 s；無 XMX；
  **probe/parse** 原 15–22 s（整檔 read），**stage/upload** 16.9 s（cold）→ 2.1–2.5 s（warm）。
- GEMM 數字的量級：S=7 q_proj (M=7,N=8192,K=5120) 8.5 ms → 69 GFLOP/s（scalar 峰值
  ~2.5 TFLOP/s → ~3%）→ 是 scalar/未 vectorize 的 bound，不是記憶體帶寬（170 GB/3.47 s
  = 49 GB/s）。需 vectorize/ILP 或 XMX 才能改善。**已做 ILP**（§4）。
- 註：第一次 profiled print 的 `encode total` 欄位有 bug（把 `pnow()` 絕對時間當 total），
  已修成 `pnow()-t_enc_ref_`；上面的數字是修後的（sum 3.464 = total 3.47）。

---

## 4. real mmap 與 GEMM 快路（實作）

### 4.1 real mmap（`SafetensorsView`）

- 舊：`ifstream` + `buf_.resize(fsize)` + `read`（27.1 GB std::vector；host RSS peak 26.5 GB、
  probe 15–22 s）。
- 新（`xpu/phase36/work/xpu-qwen3vl-encoder/src/qwen3vl_encoder_xpu.cpp`）：
  - `open()`：`::open(O_RDONLY|O_CLOEXEC)` → `fstat`（要 regular file）→ `pread` 8 B length →
    `pread` JSON header（真檔 181,104 B）→ `mmap(nullptr, fsize, PROT_READ,
    MAP_PRIVATE|MAP_NORESERVE, fd, 0)`（沒 MAP_POPULATE，page fault lazy）。
  - `STensor` 多 `uint64_t off`（相對 data_base）；`data` 只在 `finalize_views()` 時
    （整份 header 驗完後）填 mmap pointer；`parse_object` 驗
    `off0 <= off1 <= fsize_ - data_base_off_` 且 `nbytes <= fsize_ - data_base_off_ - off0`。
  - **fallback**：`mmap` 失敗或 `TE_NO_MMAP=1` → `mapped_=false`；`read_at(off, nbytes, dst)`
    以 `pread` 在 `data_base_off_+off+done` 逐段讀（loop on short read）。
  - `stage()` 的 `copy_tensor()` 使用 `st.read_at(t.off+done, n, stage_buf)`（mmap memcpy
    或 pread）＋ `t.nbytes < nbytes` 二次守衛；仍經 64 MiB pinned staging `q.memcpy`
    到 device（每 tensor 一次，同 Phase 26）。讀取失敗不再誤報 buffer overflow → 回報
    `stage: payload read failed at layer N` / `stage: embed payload read failed`。
  - `close()`：`munmap` + `close(fd)`；原檔 `PROT_READ`/`MAP_PRIVATE`（不改檔）。
- **量測**：
  - probe：**21.8 s → 0.006 s**（mmap；不用整檔；計算 header JSON 解析 1603 tensors）
  - host RSS peak：**26.5 GB → 61 MB（含 bins/data，mmap hwm）/ 8.6 MB（純 probe）**；
    8.6 MB 裡含 spot 讀 41.9 MB tensor 的 page fault。
  - S=7 encode 輸出 **bit-identical** 於 baseline；payload hash MATCH（§2.2）。
  - **mmap fallback 驗**：`TE_NO_MMAP=1` → probe ok、hash MATCH、RSS 45 MB（不整檔讀，
    只讀需要的 tensor）。
- 邊界：`mmap` 失敗（非 regular file / ENODEV / RLIMIT）自動 fallback；header length
  > 2^31 或 `8+hlen > fsize` → 拒絕；未知 dtype 的 visual.* tensor 用 `off1-off0`
  （Phase 26 邏輯保留）；檔尾越界 fail；`read_at` 再檢查 range。**沒一次映射過大**：
  只映射原檔（27 GB virtual，不佔實體；實體 = touched pages）。
- 限制：mmap `PROT_READ` 唯讀；若原檔被替換（rename/truncate）不可見——原檔照舊
  `O_RDONLY` 的 fd 映射，不影響；no MAP_POPULATE 所以第一次讀會 fault（stage 時
  16.9→2.4 s warm 也表示 page cache warm 差異）。

### 4.2 GEMM 快路（`launch_gemm_f32_i8w_ilp`，保 parity）

- 背景：GEMM 是 85.7% 的 bottle neck（§3），scalar 1 output/work-item × K 迴圈、
  69 GFLOP/s。
- 實作：`launch_gemm_f32_i8w_ilp`（`sycl_kernels.cpp`）— 1 output/work-item、K 4-way
  unroll、4 個 partial accumulator `a0..a3`、最後 `(a0+a1)+(a2+a3)` + 尾段；fp32
  reassociation → 不是 bit-identical，但 relL2 同級（見表）。
- 另 3 個候選（皆 `TE_GEMM_MODE=…` 可選、預設關）：
  - `vec`：4 欄/work-item、int8x4、同次序 → **bit-identical** 於 scalar（`cmp` same）、1.36 s。
  - `ilp2`：2 欄/work-item、2×2 partial、1.30 s。
  - `coal`：k-chunk=256 + atomic float add、**11.21 s（較慢，atomic 吃掉）**；atomic_ref
    只在 `__SYCL_DEVICE_ONLY__` 用（host stub 沒有 atomic_ref → 用 plain accumulate）。
- 預設：`Qwen3VLConfig::use_gemm_ilp=false`/`use_gemm_vec=false`（預設 scalar 不變）；
  `encode()` 讀 `TE_GEMM_MODE` env（`ilp|vec|ilp2|coal|scalar`）override。
- **量測（S=7，warm，gated）**：

| mode | encode (s) | ms/token | relL2 vs gold | maxabs | 備註 |
|---|---:|---:|---:|---:|---|
| scalar baseline | 3.47 | 495.6 | 8.333e-6 | 0.1318 | Phase 26 預設 |
| **ilp** | **1.28** | 183.2 | **7.403e-6** | 0.1182 | **2.7×**；deterministic（重跑 bit-identical） |
| vec | 1.36 | 195.0 | 8.333e-6 | 0.1318 | bit-identical 於 scalar |
| ilp2 | 1.30 | 185.7 | 9.005e-6 | 0.1436 | |
| coal | 11.21 | 1601.6 | (finite) | — | 較慢 |

- **S=16 / S=30（ilp）**：S=16 **2.04 s**（127.3 ms/tok）、relL2 **4.736e-6**、maxabs 0.0732；
  S=30 **3.42 s**（114.0 ms/tok）、relL2 **2.084e-6**、maxabs 0.0303（Phase 26：6.56/11.44 s、
  relL2 3.703e-6/1.337e-6；皆同級 PASS）。
- **S=16 VRAM peak 24.80 GiB**（xpu-smi 1 s poll，`p36_vrammon_s16_ilp.txt`）。
- **determinism**：ilp S=7 兩次輸出 bit-identical（`gemmilp_s7.f32` vs `gemmilp_s7_b.f32`，
  `cmp` 相同）；fp32 reassociation 是固定的（kernel 內次序固定）→ deterministic。
- **是否真走 fast path**：由 `TE_GEMM_MODE` 字串分流（log/prof 可見）；`ilp` 的 prof
  gemm bucket 0.783 s（vs scalar profiled 2.966 s，3.8×）→ 走的是 ilp kernel。
- 沒有改 gold-faithful fp32 語意（還是 `sum a_f32 * int8(w) * w_scale`）、沒有 int8
  activation quant、沒有 F16。**不是 XMX**。

---

## 5. XMX / oneDNN 快路評估（含事故）

### 5.1 靜態查詢（host）

```
dev.get_info<ext::oneapi::experimental::info::device::matrix_combinations>()  # 53 combos
matrix_type enum: 0=bf16 1=fp16 2=tf32 3=fp32 4=fp64 5=sint8 6=sint16 7=sint32 8=sint64 9=uint8 10=uint16 11=uint32 12=uint64
int8:  a=9,b=9,c=7,d=7  n=16 k=32  max m=8        # uint8 x uint8 -> sint32
       a=5,b=5,c=7,d=7  n=16 k=32  max m=8        # sint8 x sint8 -> sint32
       a=9,b=5 / a=5,b=9           n=16 k=32
bf16:  a=0,b=0,c=3,d=3  m=16 n=16 k=16; m=1 n=64 k=16; m=32 n=64 k=16; (32x64x32)
fp16:  a=1,b=1,c=3,d=3  (同 bf16 尺寸)
tf32:  a=2,b=2,c=3,d=3  n=16 k=8
```

- **B70 的 int8 joint_matrix 是 uint8/sint8 × uint8/sint8 → sint32，N=16、K=32，M 最大 8**
  （combo 的 `max_msize=8`）；**沒有 16×64 的 int8 tile**。
- bf16/fp16 joint_matrix 有 16×16×16 到 32×64×32（fp32 acc）。
- 以 `gemm_f32_i8w` 的形狀（M=S=7/16/30、K=5120/8192/25600、N=8192/1024/25600）：
  - int8 XMX 需要 **int8 activation**（xuan-style dynamic quant）→ Phase 26 量過 q_proj
    輸出與 gold 差 **2.6e-3**（accumulate over 50 layers 可能 >5e-3 目標），需重新定
    acceptance；且 tile M≤8 對 S=7/16/30 是很容易，但 M 很小 → XMX 效率不明。
  - bf16 XMX 需 bf16 activation / 權重（dequant to bf16）→ bf16 round 誤差 ~1e-3，
    與 gold（fp32）比可能不達 ≤5e-3 要實測；`xpu-xmx-kernels` 是 host reference（沒
    real SYCL body）。
  - 其他：attn/rope/rmsnorm 的面積小（§3：合計 ≤4.5%），XMX 就算接也省不到。

### 5.2 `xmx_i8_probe.cpp` 與事故（2026-12-24 07:31）

我寫了一個 standalone 16×64×32 `sint8/sint8 -> int32` joint_matrix kernel（`samples/
p36_te_perf/scripts/xmx_i8_probe.cpp`，host ref check 是純 CPU）：
- 第 1 次（int8）+ 第 2 次（uint8）都出現 **device-side** 例外：
  `terminate called after throwing an instance of 'sycl::_V1::exception'
   what():  joint_matrix with parameters matrix_type::sint32, use::accumulator,
   Rows=16, Cols=64 is not supported on this device` → rc=134（SIGABRT）。
- **第 2 次（uint8，07:31:06）** 觸發 **xe bcs engine reset（26→27）**：
  ```
  xe 0000:03:00.0: [drm] Tile0: GT0: Engine reset: engine_class=bcs, logical_mask: 0x1, guc_id=10, state=0x289
  Tram... ASID: 528577  Faulted Address: 0x0000c001ff8e0000  FaultLevel: 4  EngineClass: 3 bcs
  Fault response: Unsuccessful -ENOENT
  ```
  事故 log：`samples/p36_te_perf/logs/b70/p36_xmx_i8_probe_*.txt`（`p36_incident_reset26_to_27.txt`）。
- **靜態分析（結論）**：`joint_matrix` 的 `(atype,btype,ctype,dtype,Rows,Cols)` 必須在
  `matrix_combinations` 裡；我用的 `(sint8/uint8, uint8, sint32, 16, 64)` **不在**
  （int8 只有 n=16,k=32,max m=8；沒有 Cols=64）。`joint_matrix()`/`joint_matrix_mad`
  在 device code 裡 `throw exception(...)`：kernel abort → engine hang → timeout →
  xe reset。即 **tile 尺寸錯**（不是記憶體越界；fault addr 是 Xe 的內部 fault）。
  正確尺寸：**M≤8、N=16、K=32**（sint8/uint8），或 bf16/fp16 `16×16×16..32×64×32`。
- **停止處理**：事故當下立即停手、記錄、靜態分析；GPU 回 idle 0% / 228 MiB、zombie 0、
  healthy 3、Oops 6（無新）；reset 26→27 之後沒有再跑任何 XMX kernel。之後 3 個小時的
  run（scalar / ilp / vec / ilp2 / S=16..1024）全部 reset **27→27**。
- **觀察**：reset 後第一輪 run（07:35–07:38，`gemmvec_s7` 8.26 s、`gemmilp_s7` 8.18 s、
  `gemmcoal_s7` 11.21 s）明顯偏慢；07:39 起 `ilp` 1.28 s、`vec` 1.36 s、`ilp2` 1.30 s
  回到正常（重跑多次都正常；`sleep 30` 後再跑也 1.28 s，非 cache 假象）。推測是 xe
  driver reset 回復期間 GPU 效能暫時降級（未再驗證細節）。
- **XMX 評估結論**：**本階段沒有接通 XMX/oneDNN**。可行方案（下一階段）：
  1) **int8 XMX**：用 `uint8 × uint8 → sint32`、`M≤8/N=16/K=32` tile，配 xuan-style
     int8 activation quant（需與 gold 比較，Phase 26 量過 q_proj 2.6e-3 → 需重新定
     acceptance 或 hybrid：只對不需高精度的層用）；须先確認 K=5120/8192/25600 可被
     32 整除（是）且 M=S≤8 時 tile 有效率。
  2) **bf16 XMX**（joint_matrix bf16 16×16×16..32×64×32）：activation/權重 bf16；
     需量 relL2 vs gold（目標 ≤5e-3；bf16 round 可能 ~1e-3；Phase 26 的 `out.hidden_bf16`
     是 1.11e-3 = bf16 舍入底）——但 gold 是 fp32，累積 50 層需實測。
  3) **oneDNN matmul**（s8/u8 或 bf16）—— `dnnl_sycl.hpp` 2026.1 可用；但需布
     A/W layout、s8s8/bf16 轉換；同樣要實測 parity。
  4) `xpu-xmx-kernels` 的 `gemm_convrot_int8_bf16_out` 目前只是 host reference
     （`src/kernels/xmx_gemm_convrot.cpp`：`ref_gemm_convrot_int8_bf16_out` 在 host 跑、
     SYCL body 是 stub）——不能直接拿來當 XMX。
- 目前 **`use_xmx` 只是 cfg flag（Phase 16..26 的 API 保留），encode() 沒有任何 XMX
  呼叫**（Phase 26 就移除）——本階段沒動、仍沒接。

---

## 6. 長 seq sanity

| S | max_seq | mode | encode (s) | ms/token | finite | VRAM peak | reset |
|---:|---:|---|---:|---:|---|---:|---|
| 512 | 512 | ilp | 68.89 / 68.94（2 runs） | 134.5 | yes | **25,658 MiB = 25.06 GiB** | 27→27 |
| 1024 | 1024 | ilp | 179.32 / 179.27（2 runs） | 175.1 | yes | **25.49 GiB** | 27→27 |
| 16 | 256 | ilp | 2.04 | 127.3 | yes | 24.80 GiB | 27→27 |

- S=512/1024 沒有 gold（gold 只做 S=7/16/30），**只驗 finite / VRAM<28 GiB / 時間 / 安全**；
  S=512/1024 tokens = gold_tokens_s30 重複 + pos = 0..S-1（`data/tokens_s{512,1024}.bin`、
  `pos_s{512,1024}.bin`）。
- **沒有跑 S=6144**（plan 27.115 GiB，時間 >30 min 級，本階段不做）。
- S=1024 179 s 比線性外推（≈60×3）高 → 可能是 L2/帶寬效應或結構；只記錄，不深究（不在
  本階段範圍）。

---

## 7. GPU 測試矩陣（全部 gated；`run_gated_p36.sh` = phase26 gate 改路徑）

> 每個 run 都 pre/post xpu-smi、reset/oops/zombie/healthy 比對。**reset 計數**：前 26 個
> run 期間為 26（事故前）；事故後 27；之後全部 27→27。

| label | mode | S | max_seq | encode (s) | relL2 vs gold | reset | 備註 |
|---|---|---:|---:|---:|---:|---|---|
| p36_base_s7 | scalar | 7 | 256 | 3.47 | 8.333e-6 | 26→26 | baseline（phase26 源，未 mmap） |
| p36_mmap_s7 | scalar (mmap) | 7 | 256 | 10.36 (cold) | 8.333e-6 bit-identical | 26→26 | mmap 首次，cold |
| p36_mmap_s7_rerun | scalar (mmap) | 7 | 256 | 3.46 | 8.333e-6 bit-identical | 26→26 | warm；stage 2.3 s |
| p36_prof_s7 | scalar, TE_PROFILE=1 | 7 | 256 | 3.47 | — | 26→26 | 剖面 §3 |
| **p36_xmx_i8_probe** | uint8 joint_matrix | — | — | — | — | **26→27** | **engine reset（事故）；device-side joint_matrix 例外** |
| p36_postreset_s7 | scalar (mmap) | 7 | 256 | 3.49 | 8.333e-6 bit-identical | 27→27 | 事故後 sanity |
| p36_gemmvec_s7 | vec | 7 | 256 | 8.26 (post-reset degraded) | 8.333e-6 | 27→27 | 較慢：reset 後回復期 |
| p36_gemmilp_s7 | ilp | 7 | 256 | 8.18 (post-reset degraded) | 7.403e-6 | 27→27 | 同上 |
| p36_gemmcoal_s7 | coal | 7 | 256 | 11.21 | (finite) | 27→27 | 較慢 |
| p36_gemmscalar_s7_rerun | scalar | 7 | 256 | 3.47 | 8.333e-6 | 27→27 | warm |
| **p36_gemmilp_s7_b** | **ilp** | 7 | 256 | **1.28** | **7.403e-6** | 27→27 | warm；deterministic |
| p36_gemmvec_s7_b | vec | 7 | 256 | 1.36 | 8.333e-6 bit-identical | 27→27 | warm |
| p36_gemmilp2_s7_b | ilp2 | 7 | 256 | 1.30 | 9.005e-6 | 27→27 | warm |
| p36_gemmilp_s7_cold | ilp (after sleep 30) | 7 | 256 | 1.28 | — | 27→27 | 非 cache 假象 |
| p36_gemmilp_s16 | ilp | 16 | 256 | 2.04 | 4.736e-6 | 27→27 | Phase 26 = 6.56 s |
| p36_gemmilp_s16_vram | ilp | 16 | 256 | 2.04 | — | 27→27 | VRAM peak 24.80 GiB |
| p36_gemmilp_s30 | ilp | 30 | 256 | 3.42 | 2.084e-6 | 27→27 | Phase 26 = 11.44 s |
| p36_prof_ilp_s7 | ilp, TE_PROFILE=1 | 7 | 256 | 1.29 | — | 27→27 | gemm 0.783 s（3.8× 於 scalar 2.966） |
| p36_gemmilp_s512 | ilp | 512 | 512 | 68.89 | — (no gold) | 27→27 | finite；VRAM 25.06 GiB |
| p36_gemmilp_s512_vram | ilp | 512 | 512 | 68.94 | — | 27→27 | VRAM peak 25,658 MiB |
| p36_gemmilp_s1024 | ilp | 1024 | 1024 | 179.32 | — | 27→27 | finite；VRAM 25.49 GiB |
| p36_gemmilp_s1024_vram | ilp | 1024 | 1024 | 179.27 | — | 27→27 | VRAM peak 25.49 GiB |

所有 run：finite=yes；zombie 0→0；healthy=3；owner 容器 healthy；GPU idle 0% 回 228–228 MiB。
（唯一例外 = 上表的 xmx probe 事故；reset 計數 26→27。）

---

## 8. 事故 / 停止條件

- **1 次 xe bcs engine reset（26→27）**：`p36_xmx_i8_probe`（`bins/xmx_i8_probe` 用
  `uint8×uint8` `joint_matrix`，`I32C` 16×64 `sint32` accumulator）。時間
  2026-12-24 07:31:06（journal 07:31:12）；process rc=134（SIGABRT）伴隨
  `sycl::_V1::exception: joint_matrix with parameters matrix_type::sint32,
  use::accumulator, Rows=16, Cols=64 is not supported on this device`。
- 立即停手：沒有再跑 XMX；之後 27→27 全部通過。
- Oops 6→6（無新）、zombie 0、healthy 3、owner 容器 healthy、GPU 回 idle 0% / 228 MiB、
  SSH 正常；**B70 保持開機、沒有 reboot/poweroff**。
- 沒有 OOM、沒有 segfault（host）、沒有 timeout（除了 xmx probe rc=134）；
  沒有 F16；沒有動 owner venv / `~/h3-intel` / 系統套件；沒有停/重啟容器。
- 兩個可修正的非 STOP 事件：(a) 首次 profiler `encode total` print 欄位 bug（已修）；
  (b) `gemm_call` lambda 放在 `gemm_vec` 宣告之前 → host build 失敗（已修，搬到前面）。

---

## 9. 限制 / 未覆蓋 / 風險

1. **XMX 沒接**（見 §5）：`xpu-xmx-kernels` 是 host reference stub、oneDNN joint_matrix
   沒實作；int8 joint_matrix 只有 `M≤8,N=16,K=32`；16×64 觸發 reset。要繼續須從正確的
   tile 並以「小 shape、先查 combo」的 gating 開始。
2. **`use_gemm_ilp` 預設 false**：本階段把 ILP 當「可選快路」（env/flag）；要不要設預設
   需與 Phase 26 gold 的 acceptance 對齊（ilp relL2 7.4e-6 對 scalar 8.3e-6，同級；
   **不是 bit-identical**，若要 bit-identical 用 `vec`（1.36 s））。
3. **mmap vs 原檔**：`MAP_PRIVATE` 唯讀 view；若程式在 mmap 期間改檔（不會）才有
   SIGBUS 風險；`TE_NO_MMAP=1` fallback 已驗。`mmap_used()` 只在 probe 後有效。
4. **長 seq 沒 gold**：S=512/1024 只有 finite/VRAM/timing；沒有與 gold 比對。
   **S=6144 沒跑**（plan 27.1 GiB，時間長）。
5. **S=1024 的 179 s** 比 linear 外推高（S=512 68.9 → ×2.6）；可能 L2/帶寬、也可能
   activations 變大（arot/mlp_gate/mlp_up 等 O(S·I)）；沒深入分析。
6. **first-run cold 效能**：首次 run（mmap 首次、reset 後）比 warm 慢 3–8×（見 §5.2、
   §7）；steady state 才是代表值。本報告的「warm」= 同 binary 第 2 次以後。
7. `TE_PROFILE=1` 加 `q.wait()` per op → 量到的時間是各 op 的實際 GPU 時間（不是
   pipelining 總時間）；scalar profiled gemm 2.966 s vs 非-profiled 3.47 s → 這個
   差不多（也可能是 profiler 讓各 kernel 不同步後更快/慢）；以相對比例為準。
8. `xpu-xmx-kernels` 的 host reference 的 gelu/ConvRot 等的語意與 Phase 26 gold-faithful
   不同（它假設 bf16 act），即使接也要重寫。
9. 沒有 commit；bot-2 沒動；owner 系統未改。

---

## 10. 剩餘工作（下一階段）

1. **standalone pipeline 整合**：把 `xpu-qwen3vl-encoder`（text-only）接進
   xpu-pipeline 的 conditioning（Phase 26 已列）；vision tower / 3 軸 M-RoPE / token tags。
2. **XMX/oneDNN fast-path**（若要做）：用 `matrix_combinations` 查到的
   `sint8/uint8 → sint32`（M≤8,N=16,K=32）tile，先寫純 host-ref check 再 gated 小 shape；
   或 bf16 joint_matrix（16..32×64×32）。
3. **audio fast-path coverage**：audio VAE / AV-VD 的 oneDNN 快路（Phase 31 等）。
4. **sparse b64 回歸**：維持 Phase 30 R2 512 ms fallback（Phase 35 結論）。
5. **真 weights precision gate**：sparse 在真 weights 的 relL2（合成資料無法判斷 ≤5e-3）。
6. **video decoder gold**：video VAE decode gold parity（Phase 34 已做 encode gold）。
7. **TE 長 seq**：S=6144（plan 27.115 GiB）需要 chunked activations 或 streaming
   weights；以及 S=512/1024 的真 weights gold。
8. **mmap 後的 stage 時間**：warm stage 2.1–2.5 s（同比 Phase 26 的 16.7–16.8 s 是 cold
   整檔 read；現在 mmap + page cache）——若要再快可平行 pread/page fault。

---

## 11. 交付清單

| 路徑 | 內容 |
|---|---|
| `XPU_PORT_PHASE36.md` | 本報告 |
| `xpu/phase36/work/xpu-qwen3vl-encoder/` | phase36 樹（= phase26 + mmap + ILP GEMM + profiler + env hooks） |
| `xpu/phase36/patches/p36_te_mmap_and_gemm_ilp.patch` | 4 檔 682 行；對 phase26 樹 `git apply --check -p1` OK、套後 byte-exact |
| `xpu/phase36/patches/README.md` | patch 逐項說明 |
| `samples/p36_te_perf/scripts/{te_parity_p26.cpp,run_gated_p36.sh,parity_p36.py,probe_mmap_test.cpp,rss_probe.cpp,xmx_i8_probe.cpp,mon_vram.sh}` | 驅動/parity/gate/mmap 驗證/XMX probe |
| `samples/p36_te_perf/logs/b70/` | 所有 gated run 的 pre/output/post + vrammon + incident 記錄（p36_*） |
| `samples/p36_te_perf/results/` | （可選）結果摘要；原始輸出在 B70 `/tmp/xuan-xpu-p36/data/`（如 base_s7.f32、gemmilp_s7_b.f32 等——大檔不全部帶回） |
| B70 `/tmp/xuan-xpu-p36` | **保留**（~50 MB）供核對；清理：`ssh b70 'rm -rf /tmp/xuan-xpu-p36'` |

---

## 12. 收尾（B70 狀態，2026-12-23 23:5x UTC 量測）

- uptime 1 day 15:xx（**無 reboot；保持開機**）、GPU Util 0%、GPU Mem 228 MiB、reset **27**
  （本階段 +1，事故）、oops **6**（無新）、zombie **0**、healthy **3**、owner 容器 healthy、
  SSH 正常、host RAM 可用 ~29 GiB。
- `/tmp/xuan-xpu-p36` 保留（work/bins/logs/data/scripts/snap/hoststub）。
- 沒有 commit、沒有動 bot-2、沒有動 owner venv / `~/h3-intel` / 系統套件、沒有停/重啟容器、
  沒有 F16、沒有 poweroff/reboot。
