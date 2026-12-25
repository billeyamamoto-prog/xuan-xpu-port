# XPU 第二十一階段：修復 bf16-attn GPU kernel 的 SLM/launch 事故 + 安全小 shape 驗證（item 91）

日期：2026-12-23（UTC）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_PHASE20.md`（elementwise 14/14、fusion 7/7 PASS；`xpu-bf16-attn`
第一個 case S=64,H=2,D=64,causal=1 → host SIGSEGV ×2 + xe BCS engine reset ×2
→ 停止條件停手；xmx / sparse-attn / conditioning 未跑）。

**本階段結果一句話**：Phase-20 的 crash kernel 已被一個**無 SLM、無 barrier、純
global 讀**的 scalar `bf16_flash_kernel_scalar` 取代（`gws = S*H*lws ≤ 98,304` 在
host 端計劃並在 submit 前用 device `max_work_group_size` 再驗一次），並另外修好
**host reference 的迴圈上界 bug**；B70 上 7 個 tier（S=16…256、H=1–2、D=16/32/64/128、
causal 與 non-causal）共 **10 PASS / 0 FAIL**，relL2 1.4–1.7e-3（只是 bf16 輸出
rounding 對 f32 reference），全部 finite；**`Engine reset` 計數維持 21（無新 reset）**、
GPU idle、owner 容器 healthy、0 zombie、B70 全程開機（uptime 連續）。其餘模組本次沒跑。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **修了什麼** | ① `xpu_bf16_attn.cpp`：phase-20 `bf16_flash_kernel`（兩個 64×128 bf16 `local_accessor`、每 work-item 寫同一組 SLM offset、無 barrier、`gws=S*H`、`lws=64`）→ 換成 `bf16_flash_kernel_scalar`：**0 SLM、0 barrier**，一個 work-group（lws 個 d 元素）處理一條 (q-row, head) 輸出列，每個 work-item 自己對 K/V 列做 online softmax（純 global 讀）。② 新增 host 端 `bf16_flash_launch_plan()`（CPU 可審核：lws / rows / gws / work_items / slm_bytes=0），submit 前再對 `max_work_group_size` 驗 lws，`gws ≤ 98,304` 硬上限。③ **修 host reference `bf16_flash_reference_f32` 的迴圈上界**：原 `for (t = 0; t <= s || !causal; ++t)` 對 non-causal 永遠為真（無限迴圈 → 越界讀 → CPU segfault）；causal 時該條件剛好是 `t <= s`（安全，但寫法本身就 bug）；改成 `t < (causal ? s+1 : S)`。④ kernel 端 `acc[16]` 加 `nd <= 16` 防護。 |
| **跑了什麼** | `icpx -fsycl -O3 -std=c++20`（oneAPI 2026.2.1）在 B70 建置 `smoke_attn`（155,776 bytes）；先 `--plan`（CPU-only，無 device touch）確認全部 tier 的 plan、cap-probe 與 D>128 被拒；再**逐 tier** 一個 process 一次跑一個 tier，前後檢查 `xpu-smi` / `dmesg Engine reset` / zombie / docker。 |
| **測試結果** | **10 PASS / 0 FAIL**：tier1 S=16,H=1,D=16 non-causal relL2 1.600e-3、causal 1.400e-3；tier2 S=32,H=1,D=32 1.637e-3 / 1.444e-3；tier3 S=64,H=1,D=64 1.673e-3；**tier4 S=64,H=2,D=64（phase-20 crash shape）1.646e-3**；tier5 S=256,H=2,D=64 1.649e-3；tier6 S=32,H=1,D=128 1.635e-3、S=64,H=2,D=128 causal 1.496e-3；tier7 S=128,H=2,D=128 1.679e-3。全部 finite、maxabs ≤ 1.92e-3。合併 tier 1–5 單一 process 也是 7 PASS / 0 FAIL。 |
| **timing** | 首次 launch 1.28–53 ms（含 JIT/queue 啟動成本；第一次 tier1 是 53 ms，重跑 1.67 ms）；穩定態：S=16 0.08–1.3 ms、S=32 0.15 ms、S=64 0.5 ms、S=256 2.26 ms、S=128/H=2/D=128 3.19 ms。**不是**穩態 throughput，只是小 shape sanity。 |
| **SLM / launch 審計** | plan 全部 `slm_bytes=0`；SPIR-V（device bundle，`clang-offload-bundler --unbundle` 取出）確認：`OpVariable` 只有 2 個 Input builtin（`GlobalInvocationId` / `LocalInvocationId`）與 1 個 Function 儲存變數；**`OpTypePointer` 的 storage class 完全沒有 Workgroup（4）**、**沒有 `OpControlBarrier`**、沒有 private array、沒有 work-group 配置 → 真的 0 SLM。work-items 最多 32,768（tier5）≤ 98,304。 |
| **事故** | 本次第一輪 tier-1 前先遇到 2 次 **host-user segfault**（dmesg 94019 `smoke_attn`、94077 `dbg_ref`），**都不是 xe reset**（reset 計數維持 21）——原因是 host reference 的 `t <= s || !causal` 迴圈 bug。修正後再也沒有 segfault、reset、Oops。 |
| **未執行** | `xpu-xmx-kernels`、`xpu-sparse-attn`、`xpu-conditioning`、`xpu-cross-attn-grounding`、`xpu-qwen3vl-encoder`、`xpu-addguide-*`、`xpu-lora-upscale-*` 這次都沒有跑（依本階段範圍只做 bf16-attn + 安全小 shape）。**沒有** `XPU_BF16_ATTN_USE_XMX_FASTPATH`（phase-13e joint_matrix 快路徑）的 GPU 驗證，也未開啟。**沒有**真 weights / owner gold / 大 shape（S=11221 沒跑）。 |
| **交付** | 本檔、`xpu/phase21/snapshot/`（phase-20 snapshot + 修復）、`xpu/phase21/patches/`（4 個 patch + README，`git apply` 驗過，套後與 snapshot byte-exact）、`samples/p21_bf16_attn/{logs,scripts,README.md}`。無 commit。 |
| **B70 狀態** | 開機（uptime 1 day 2h14 連續，沒有 reboot）、GPU idle 0% / 415 MiB、owner 容器 3 healthy、0 zombie、`Engine reset`=21（無新 reset、無 Oops）、SSH 正常、`/tmp/xuan-xpu-p21` + `/tmp/p21bins` 保留供核對。 |

---

## 1. Root cause 分析（靜態）

### 1.1 Phase-20 crash kernel（真正的缺陷）

`xpu/phase20/snapshot/xpu-bf16-attn/src/xpu_bf16_attn.cpp` 的 phase-20
`bf16_flash_kernel`（patch：`xpu/phase20/patches/p20_xpu-bf16-attn_src_xpu_bf16_attn.cpp.patch`）
是這樣寫的：

```cpp
// launch: nd_range<1>(gws = S*H, lws = 64)
local_accessor<__hip_bfloat16, 2> smem_k{range<2>(64, 128), cgh};   // 16 KiB
local_accessor<__hip_bfloat16, 2> smem_v{range<2>(64, 128), cgh};   // 16 KiB
...
for (r < klen) for (dd < D) { smem_k[r][dd] = ...; smem_v[r][dd] = ...; }   // 沒有 tid 分區、沒有 barrier
...
for (i < n) { ... smem_k[r][dd] ... smem_v[r][dd] ... }                   // 所有 64 個 work-item 讀寫同一組 SMEM offset
```

靜態審計找到的具體問題：

1. **SLM 所有權錯（最主要的懷疑）**：kernel 把 `local_accessor` 當成「每個
   work-item 私有」在用，但 `local_accessor` 是 **work-group 共享**的 SLM。同一個
   work-group 內 64 個 work-item 都用同一個 `r, dd` 寫 `smem_k/smem_v`，彼此覆寫、
   互相讀到對方的資料（data race）；而且**沒有 `group_barrier`**。所有 thread 同時
   寫同一塊 SLM，再穿插讀取，實際上等效於寫入尚未完成就被讀。
2. **SLM 大小/生命週期**：兩個 `local_accessor<bf16,2>(64,128)` = 2 × 16 KiB =
   **32 KiB / work-group**，B70（XVE）SLM 是 128 KiB / XVE，大小本身合規；但
   「每個 work-item 一份 64×128 tile」的概念根本不成立（64 個 work-item × 32 KiB
   需要 2 MiB，實際上只有一份）。崩潰成因是 **同一份 SLM 的 race / 無 barrier**
   而非超量；`xpu-smi` / `dmesg` 的 Faulted Address 是 device 端 fault。
3. **launch 設定**：`gws = S*H`、`lws = 64` 沒有任何上限檢查（`S*H > 98,304` 時
   就超過 port rule）；`lws` 也沒對 `max_work_group_size` 檢查（B70 = 1024，這次
   剛好 OK）。
4. **private array**：`float o[128]`（512 B）、`int32_t mindex[128]`（512 B）在
   `-O3` 下可能 spill；但這不是崩潰主因（只是正確性/效能問題）。
5. **kernel 參數**：`__hip_bfloat16` 是 host stub 的 struct（`.bits`），在 `-fsycl`
   下（oneAPI）沒有 `__hip_bfloat16(float)` constructor；phase-20 寫的
   `__hip_bfloat16{0.0f}` 其實無法 compile（除非編譯成 host stub）。phase-20 的
   `bf16_flash_kernel` 沒有用到 `__hip_bfloat16{0.0f}`（它用 `static_cast<float>`），
   但 `bf16_flash_reference_f32` 用 `__hip_bfloat16(float)` ctor — 在 B70 上這是
   `xpu-superbuild/common/sycl/sycl.hpp` 的 `include_next` 提供的 portable struct
   (`.bits`)，所以能編。

**Phase-20 的 crash 證據**：dmesg 92662 是 `smoke_attn` host SIGSEGV（`ip 0x4077b6`），
92663 是 `xe ... Faulted Address ... Engine reset: engine_class=bcs`。兩者相隔 ~1 s：
device 先 fault（kernel 被提交到 device，BCS engine reset），host process 接著
segfault。phase-20 的 segfault Code bytes（`f3 41 0f 6f 14 47 / 0f 57 db / 66 0f 69 da /
66 0f ef e4 / 66 0f 61 e2`）與 phase-21 重建二進位裡 `bf16_flash_reference_f32` 的
QK dot 內圈（0x4077e5 起）幾乎一模一樣 → **不能排除** phase-20 的 host segfault
也有 host-reference 的成分（見 §1.2）。phase-20 第一個 case 是 causal=1（reference
對 causal 是安全的），所以 **kernel 仍是 phase-20 device fault 的主因**；但
phase-20 的 reference `t <= s || !causal` 對「第二個 case（non-causal）」本來就會
segfault — 剛好被第一個 case 的 crash 蓋掉了。

### 1.2 Host reference 的迴圈上界 bug（這次新發現，與 kernel 無關）

phase-19/20 的 `bf16_flash_reference_f32`：

```cpp
for (int32_t t = 0; t <= s || !causal; ++t) {
    if (causal && t > s) break;
    ...
}
```

- `causal == true`：條件 `t <= s` → t = 0..s，安全（break 永遠不會觸發）。
- `causal == false`：`!causal` 是 true → **條件永遠為真** → t 無限增長 → 讀
  `k`/`v` 越過 buffer → **host-user SIGSEGV**（`ip` 落在 reference 內圈、`movdqu
  (%r15,%rax,2)`）。`if (causal && t > s) break` 在 non-causal 不會執行，所以沒有救。

**這正是 phase-21 第一輪 tier-1（S=16,H=1,D=16, causal=0）segfault 的原因**：
dmesg 94019（`smoke_attn`）與 94077（只呼叫 reference 的 `dbg_ref`）都是 CPU
segfault，**沒有** xe reset（reset 計數仍是 21）。修好 reference 後，tier1 的
causal=0 與 causal=1 都 PASS。這個 bug 在 Phase 19/20 就存在，只是 phase-20 在
第一個（causal）case 先 crash 所以從來沒有跑到 second case。

### 1.3 其他（本次順手修正 / 加防護）

- `D > 128`、`block_kv` 等參數改為 host plan 檢查，不合則回傳空 `event`（不 submit）。
- `output_f16` 路徑保留（`_Float16` 寫出）；但這次 smoke 只測 bf16 輸出。
- host 端改用 `malloc_host` pinned staging（`smoke_common.hpp` 的 `PinnedBuf`）+
  `queue::memcpy`（phase-20 用 `std::vector` 的 host pointer 直接 `q.memcpy`，在
  device 上仍可用但不算 pinned）；kernel 只拿 device pointer。
- 每次 launch 後都用 `event.wait_and_throw()` + `q.wait_and_throw()` 合作等待，
  錯誤以 `std::exception` 回報（不會等到 process exit 才被回收 → 不會再有 phase-20
  那種「segfault at exit」）。
- SPIR-V 檢查（device bundle 由 `clang-offload-bundler --unbundle` 取出，
  `/tmp/p21bins/dev/smoke_attn.spir`）：`OpVariable` 只有 2 個 Input builtin
  （GlobalInvocationId / LocalInvocationId）與 1 個 Function 儲存變數；
  **沒有 storage class = Workgroup（4）的 pointer/variable**、沒有 `OpControlBarrier`、
  沒有 `OpTypeArray` 的 work-group 配置 → 這個 kernel 真的不分配任何 SLM。
- **`lws` 的選擇**：`D ≤ 8 → 8`、`D ≤ 16 → 16`、`D ≤ 32 → 32`、其餘 `64`。
  每個 work-item 擁有 `nd = ceil(D/lws)` 個 d（`D=128, lws=64 → nd=2`）；`acc[16]`
  有 `nd <= 16` 防護（host plan 保證）。
- device 端 `max_work_group_size`（B70 = 1024）在 launch 前檢查；如果 `lws` 超限會
  往下調並重算 gws，仍在 cap 內才 submit。
- `max_work_items` 上限：383, 98,304 等常數保留；`gws > 98,304` → plan 拒絕
  （cap-probe S=4096,H=8,D=64 被拒；D=256 被拒）。

---

## 2. 修正後 kernel（phase 21）

`xpu/phase21/snapshot/xpu-bf16-attn/src/xpu_bf16_attn.cpp`：

- `bf16_flash_kernel_scalar(...)`：`nd_item<1>`、無 `local_accessor`、無
  `group_barrier`。`gid → wg = gid / lws → (s,h)`；`lid → d0`（d0 ≥ D 的 lane
  直接 return，不做工作）。每個 work-item 自己跑 online softmax：
  `m,l`（f32）+ 自己的 `acc[i]`（`i` 是 d 元素 strided by `lws`），
  對 `t < (causal ? s+1 : S)` 做 `sv = dot(q[s,h,:], k[t,h,:]) * attn_scale`、
  `m_new = max(m, sv)`，`alpha = exp(m − m_new)`、`l *= alpha`、`acc[i] *= alpha`，
  `p = exp(sv − m)`、`l += p`、`acc[i] += p * v[t,h,d]`；最後 `out = bf16(acc/l)`（RNE）。
  這個 reduction 次序與 host reference 完全相同（bit-exact 至最終 bf16 rounding），
  所以 relL2 只是 bf16 rounding 的大小（~1.5e-3）。
- `bf16_flash_launch_plan(S,H,D,causal,output_f16,attn_scale, LaunchPlan*[, err])`：
  host 端純計算，回傳 `lws / rows / gws / work_items / slm_bytes=0 / shared_wg=1`。
- `launch_attn_bf16_flash_xpu(...)`：`D>S`、`S<=0`、`D>128` → 回傳空 event；
  plan 失敗 → 空 event；否則 `nd_range<1>(gws, lws)` 提交
  `bf16_flash_kernel_scalar`（`lws` 已對 device 驗證）。
- **phase-13e 快路徑**（`xpu/phase13/xpu_bf16_attn`：32×64×32 joint_matrix、
  `AttnFast32Slm` ~112 KiB，B70 已驗證 S=11221 finite、relL2 1.47e-3、4261 ms/call）
  以 `XPU_BF16_ATTN_USE_XMX_FASTPATH` 選擇性編入（D == 128、non-causal、bf16 輸出），
  **預設關閉**，本階段**沒有**在 GPU 上跑它。它的 launch 已有
  `kMaxGroupsPerWave2 = 98304/64 = 1536` 上限（原本 phase-13 就有）。
- `bf16_flash_reference_f32`：修正上界 `t_end = causal ? s+1 : S`。
- header：新增 `LaunchPlan` 與兩個 `bf16_flash_launch_plan` 宣告（不改既有 API）。

patch：`xpu/phase21/patches/p21_xpu-bf16-attn_src_xpu_bf16_attn.cpp.patch`
（643 行 diff）與 `p21_xpu-bf16-attn_include_xpu_bf16_attn.hpp.patch`。新檔（smoke
driver）是 `p21_new_p21_smoke_smoke_attn.cpp.patch`、`p21_new_p21_smoke_smoke_common.hpp.patch`。
（`git apply -p1` 對 phase-20 snapshot 驗過，套後與 `xpu/phase21/snapshot/` byte-exact。）

---

## 3. Build 與安全 gate（怎麼重現）

```bash
# 工作樹 → B70（samples/p21_bf16_attn/sync_snapshot_p21.sh）
tar cf /tmp/p21snap.tar -C xpu/phase21/snapshot .
scp -q /tmp/p21snap.tar b70:/tmp/p21snap.tar
ssh b70 'rm -rf /tmp/xuan-xpu-p21 && mkdir -p /tmp/xuan-xpu-p21 && cd /tmp/xuan-xpu-p21 && tar xf /tmp/p21snap.tar'
# B70 build（samples/p21_bf16_attn/build_smoke_p21.sh）
source /opt/intel/oneapi/setvars.sh
cd /tmp/xuan-xpu-p21 && mkdir -p /tmp/p21bins
icpx -fsycl -O3 -std=c++20 -I xpu-superbuild/common -I p21_smoke -I xpu-bf16-attn/include \
     p21_smoke/smoke_attn.cpp xpu-bf16-attn/src/xpu_bf16_attn.cpp -o /tmp/p21bins/smoke_attn
/tmp/p21bins/smoke_attn --plan          # CPU-only plan audit（無 device touch）
# 逐 tier（samples/p21_bf16_attn/run_smoke_p21.sh 封裝 pre/post 檢查）
/tmp/p21bins/smoke_attn --only 1        # tier1: S=16,H=1,D=16
/tmp/p21bins/smoke_attn --only 4        # tier4: S=64,H=2,D=64（phase-20 crash shape）
/tmp/p21bins/smoke_attn --tier 5        # tier1–5 同一 process
```

Build 結果：`icpx -fsycl` exit 0，`smoke_attn` 155,776 bytes；`--plan` exit 0 且
所有 tier 的 plan 都是 `slm_bytes=0`。`--plan` 也確認 cap-probe（S=4096,H=8,D=64）
與 D=256 被拒（`work-items exceed 98,304 cap` / `D > 128 not supported`）。

安全 gate（每次跑前/跑後）：`sudo -n xpu-smi stats -d 0`（GPU Util /
Compute / Memory Used / Power）、`uptime`、`ps -eo stat | grep -c ^Z`、
`sudo -n docker ps`（owner healthy 數）、`sudo -n dmesg | grep -c 'Engine reset'`。
`Engine reset` 計數前後都是 21，從未改變 → 沒有新 reset。中止條件是「新 reset 或
crash」，本次沒有觸發（除了修 reference 前的兩次 CPU segfault，見 §5）。

---

## 4. 測試矩陣（實際跑過的）

`smoke_attn` 每個 tier：synthetic bf16 Q/K/V（與 phase-20 smoke 相同的 seed：
1001+S/1011+S/1021+S）、device 端 `malloc_device` + `malloc_host` pinned staging、
`nd_range<1>` launch、`event.wait_and_throw()` + `q.wait_and_throw()`、`d2h`、
與 host `bf16_flash_reference_f32` 比較（f32）。relL2 用 f32 reference 當分母；
輸出 bf16 RNE → 理論上 relL2 ~ bf16 量化大小（1.4–1.7e-3）。

| tier | case | lws | gws | slm | relL2 | maxabs | finite | 結果 | timing |
|---|---|---|---|---|---|---|---|---|---|
| 1 | S=16 H=1 D=16 causal=0 | 16 | 256 | 0 | 1.600e-03 | 9.689e-04 | yes | **PASS** | 1.279 ms（單獨跑第一次 53.068 ms） |
| 1 | S=16 H=1 D=16 causal=1 | 16 | 256 | 0 | 1.400e-03 | 1.922e-03 | yes | **PASS** | 0.080 ms |
| 2 | S=32 H=1 D=32 causal=0 | 32 | 1024 | 0 | 1.637e-03 | 4.861e-04 | yes | **PASS** | 0.155 ms（單獨 1.133 ms） |
| 2 | S=32 H=1 D=32 causal=1 | 32 | 1024 | 0 | 1.444e-03 | 1.921e-03 | yes | **PASS** | 0.152 ms |
| 3 | S=64 H=1 D=64 causal=0 | 64 | 4096 | 0 | 1.673e-03 | 4.864e-04 | yes | **PASS** | 0.496 ms（單獨 1.651 ms） |
| 4 | S=64 H=2 D=64 causal=0 **(phase-20 crash shape)** | 64 | 8192 | 0 | 1.646e-03 | 4.880e-04 | yes | **PASS** | 0.503 ms（單獨 1.943 ms） |
| 5 | S=256 H=2 D=64 causal=0 | 64 | 32768 | 0 | 1.649e-03 | 2.441e-04 | yes | **PASS** | 2.257 ms（單獨 3.403 ms） |
| 6 | S=32 H=1 D=128 causal=0 | 64 | 2048 | 0 | 1.635e-03 | 9.627e-04 | yes | **PASS** | 1.405 ms |
| 6 | S=64 H=2 D=128 causal=1 | 64 | 8192 | 0 | 1.496e-03 | 1.928e-03 | yes | **PASS** | 0.949 ms |
| 7 | S=128 H=2 D=128 causal=0 | 64 | 16384 | 0 | 1.679e-03 | 4.870e-04 | yes | **PASS** | 3.189 ms |

**10 PASS / 0 FAIL**（逐 tier 單獨 process 的 log：`samples/p21_bf16_attn/logs/p21_attn_t{1..7}.log`）。
合併 tier 1–5 單一 process（`--tier 5`）：**7 PASS / 0 FAIL**
（`logs/p21_attn_tier5_all.log`）。每個 case 都是 `finite=yes`；`maxabs` ≤ 1.93e-3
（causal 的 maxabs 較大是因為 causal softmax 的輸出值尺度不同，仍在 bf16 量化級）。

- 沒有跑大 shape（S=11221、H=56、D=128 沒跑）；沒有真 weights / owner gold。
- 沒有跑 `XPU_BF16_ATTN_USE_XMX_FASTPATH`（phase-13e joint_matrix 快路徑）的 GPU
  驗證；這條路徑是**分開的 kernel**（SLM struct、64-thread WG、sub-group
  joint_matrix），本階段只把它以 opt-in macro 保留下來。
- timing 是 `std::chrono::steady_clock` 前後包 launch + `wait_and_throw`，包含
  首次 JIT/queue 啟動；不是穩態吞吐。

---

## 5. 事故 / 停止情況（本階段）

| 時間（dmesg） | 事件 | 嚴重度 |
|---|---|---|
| 92662–92663 | **Phase-20**（前一個階段）：`smoke_attn` host SIGSEGV + `xe ... Engine reset bcs` ×1 | 已在前一階段記錄 |
| 92689–92691 | **Phase-20** 第二次：再 segfault + reset | 前一階段記錄 |
| 94019 | **Phase-21 第一次 tier-1**：`smoke_attn` host SIGSEGV（`at 3b8e0000 ip 0x407a00`，CPU 3）— 在 **host reference** 的 PV 內圈（causal=0 的 `t <= s || !causal` 無限迴圈） | CPU fault；**無** xe reset（reset 仍 21） |
| 94077 | 用來隔離的 `dbg_ref`（只呼叫 `bf16_flash_reference_f32`，S=16,H=1,D=16）host SIGSEGV（`ip 0x403200`，CPU 18），同一內圈 | CPU fault；**無** xe reset |

- 兩次都是 **host-user CPU segfault**，不是 device fault，也不是 xe engine reset；
  `Engine reset` 計數在 94077 之後一直是 21。
- 修好 `bf16_flash_reference_f32` 之後（`t_end = causal ? s+1 : S`），tier1 重跑 → 2 PASS，
  其後所有 tier 全部 PASS，沒有任何 segfault / reset / Oops。
- 這也解釋了 Phase-20 報告 §4 的「Segfault at 26848000 ip 00000000004077b6」：那個 IP
  的指令序列（`f3 41 0f 6f 14 47` 的 bf16 載入 + `punpckhwd/punpcklwd` +
  `mulps/addps`）與這次重建 binary 裡 reference 的 QK dot 內圈（0x4077e5 起）一致；所以
  phase-20 的 host segfault 很可能**部分**也是 reference（尤其 phase-20 第二個
  case 是 non-causal），而 device 端的 `xe ... Engine reset` 則是 phase-20 的
  kernel（SLM race）造成——兩者都要修才安全。
- **沒有**新的 xe reset、沒有 Oops；B70 沒有 reboot、沒有 `xpu-smi reset`、沒有停/重啟
  owner 容器、沒有動 owner venv / `~/h3-intel` / 系統套件、沒有 commit。

---

## 6. 剩餘 blocker 與下一步（Phase 22 建議）

1. **bf16-attn 的 phase-13e 快路徑（XMX joint_matrix）**：`XPU_BF16_ATTN_USE_XMX_FASTPATH`
   打開後先在 B70 用小 shape（D=128、non-causal）驗證，再逐級上 S=128/256/1024；
   SLM 是 ~112 KiB / work-group（B70 128 KiB/XVE，1 WG/XVE），所以必須先確認
   work-group 數量/佔用；不要和 scalar 路徑一起跑。若需要 causal，phase-13e 沒有
   causal 分支（它只有 full attention），要先決定 causal 要怎麼做。
2. **`xpu-xmx-kernels`**：joint_matrix 16x16x16 bf16 GEMM（M,N,K ≤ 64、16 的倍數）
   先單獨在 GPU 上跑 vs host reference（`p20_smoke/jm_gemm.hpp` 已經寫好但沒執行）；
   再擴到 `gemm_convrot_int8_bf16_out`、`gemm_int8_bf16_out`。那個 module 的
   `attention_bf16` 目前是 host reference（不是 device kernel）——要在 device 上跑
   需要真的寫 kernel。
3. **`xpu-sparse-attn`**：它的 `attn_sparse_xpu.cpp` 有大量 SLM（`smem_q/smem_k/smem_cand`），
   要先做跟這次 bf16-attn 一樣的 **SLM 所有權 + barrier + launch cap** 審計，然後小
   shape `nd_range<3>` 的 driver 與 dense reference 對照（topk 1.0 → 近 dense）。
4. **`xpu-conditioning`**：照 `xpu-elementwise` 的寫法寫 device kernels（condition_proj
   的 bf16 GEMM+bias、patch embed / AdaLN GEMV / RMSNorm+mod / QK RoPE 的 scalar
   elementwise），對 host reference。
5. **`xpu-cross-attn-grounding`、`xpu-qwen3vl-encoder`、`xpu-addguide-*`、
   `xpu-lora-upscale-*`**：device kernels 存在但**沒有**在 GPU 上跑過；要先各自
   小 shape 的 launch/SLM 審計。
6. **真 weights / gold parity**：照原順序；`xpu-lora-upscale` Stage C 真權重、
   video/audio VAE 真權重、DiT int8 ConvRot gold（Phase 6 gold ref shape）。
7. **安全 gate 不變**：每個新的 GPU kernel 先 `--plan` 式 CPU 審計、最小 shape、
   前後 `xpu-smi` / `dmesg Engine reset` / zombie 檢查，一個 reset 就停手並回報；
   **不要**在同一個 kernel 上反覆盲試。這次的教訓：**host reference 也要一起審計**
   （reference 的迴圈上界 bug 讓 phase-20/21 都出現 CPU segfault）。

---

## 7. 交付清單

| 路徑 | 內容 |
|---|---|
| `XPU_PORT_PHASE21.md` | 本報告 |
| `xpu/phase21/patches/p21_xpu-bf16-attn_src_xpu_bf16_attn.cpp.patch` | phase-20 → phase-21 的 `xpu_bf16_attn.cpp` 修正（scalar no-SLM kernel + plan + reference 迴圈修正 + opt-in phase-13e 快路徑） |
| `xpu/phase21/patches/p21_xpu-bf16-attn_include_xpu_bf16_attn.hpp.patch` | `LaunchPlan` 與 `bf16_flash_launch_plan` 宣告 |
| `xpu/phase21/patches/p21_new_p21_smoke_smoke_attn.cpp.patch`、`p21_new_p21_smoke_smoke_common.hpp.patch` | 新的 tiered smoke driver 與 harness（含 pinned staging） |
| `xpu/phase21/patches/README.md` | patch 說明與 root cause |
| `xpu/phase21/snapshot/` | phase-20 snapshot + 上面 4 個改動（`xpu-bf16-attn/`、`p21_smoke/`）；`p20_smoke/` 保留 |
| `samples/p21_bf16_attn/logs/p21_plan_audit.log` | CPU-only launch plan audit（無 device touch） |
| `samples/p21_bf16_attn/logs/p21_attn_t{1..7}.log` | 每個 tier 的 GPU smoke 輸出（10 PASS / 0 FAIL） |
| `samples/p21_bf16_attn/logs/p21_attn_tier5_all.log` | tier 1–5 單一 process（7 PASS / 0 FAIL） |
| `samples/p21_bf16_attn/logs/p21_build_smoke_attn.log` | `icpx -fsycl` build log（空 = clean） |
| `samples/p21_bf16_attn/logs/p21_spirv_audit.txt` | device SPIR-V 審計：無 Workgroup storage、無 barrier → 0 SLM |
| `samples/p21_bf16_attn/logs/p21_incident_timeline.txt` | 本階段的 2 次 host segfault（94019/94077，CPU fault，無 xe reset） |
| `samples/p21_bf16_attn/logs/b70_safety_before.txt` / `b70_safety_final.txt` | 跑前/跑後的 B70 安全狀態（GPU idle、reset=21、0 zombie、owner healthy） |
| `samples/p21_bf16_attn/{sync_snapshot_p21.sh,build_smoke_p21.sh,run_smoke_p21.sh,README.md}` | 重現腳本與說明 |
| B70 `/tmp/xuan-xpu-p21`（4.2 MB）、`/tmp/p21bins/`（`smoke_attn`、`smoke_attn_rebuild`、`dbg_ref`、`dev/smoke_attn.spir`、logs） | **保留**供核對；`smoke_attn` 可再跑（小 shape 安全）但不要再大 shape |

**沒有 commit。** bot-2 原目錄未動。B70 開機、GPU idle、owner 容器 healthy、無 zombie。
