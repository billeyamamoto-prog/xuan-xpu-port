# XPU 第六十九階段：Phase 69 p68b compact SLM 優化首上 GPU（`P68_OPT_TILE=1`；runtime SLM cap 查詢 → 保守 R_t=32/2；單次 gated native R=64 run — **GATE PASS**）

日期：2026-12-25（CST 16:30–16:45；UTC 08:30–08:45）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p69`（由 `/tmp/xuan-xpu-p68b` `cp -a` 派生；**保留**）；`/tmp/xuan-xpu-p68`、`/tmp/xuan-xpu-p68b`、`/tmp/xuan-xpu-p67`、`/tmp/xuan-xpu-p66` 未改（md5 同 p68 記錄）· bot-2 / NIMNIM 原檔未改（唯讀）· 未改 owner venv／`~/h3-intel`／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit。

環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1（`icpx 2026.2.1.20261118`）、oneDNN 2026.1.1（`-I /opt/intel/oneapi/dnnl/2026.1/include -L .../lib -ldnnl -Wl,-rpath,...`）、g++ 13.3.0、uptime 3:46（同 12:54 +08 開機）。**pre-run baseline（08:30:26Z 手動、08:40:08Z 再查）engine_resets=0、Oops=0、OOM=0、zombies=0、owner healthy=3、GPU idle（util 0%、mem 228 MiB、power 58–59 W、temp 43 °C、1200 MHz）、host avail 29,123 / 29,002 MiB；run gate baseline（08:40:14Z）resets=0/oops=0/oom=0/zombies=0/healthy=3/avail 29,062 MiB。**

> **本階段結論（一句）**：用 **非 launch 的 SYCL device query** 確認 B70 runtime `local_mem_size` = **131,072 B/WG**（max WG 1024）→ KV compact prologue 2,048 B/WG 在 R_t=64 會**剛好等於 cap（零 driver 餘量）**，故保守以 `P69_KV_SLM_CAP=65536` 選 **KV R_t=32（2 tiles，SLM 65,536 B）**、MLP `P69_MLP_SLM_CAP=131072` 選 **R_t=2（32 tiles，SLM 116,736 B，餘 14,336 B）**；wrapper 另加 runtime `local_mem_size` 查詢 + `slm_cap_hw/slm_cap_used/slm_total` print（無改 kernel/arithmetic/gate）。重建 native+ASan **0 err/0 warn**、ASan `--no-gpu` preflight rc=0、rehearse rc=0、reject 7/7 PASS。**只跑一次** gated native R=64 run（新 tag `minharness_mlp_R64_p69_opt`，`P68_OPT_TILE=1` + `P66_PROFILE*`）：**rc=0、wall 1.249 s、GATE PASS、gate failures=0**、parity **逐位同 p67/p68**（KV q/k/v 2.908220e-03/2.862497e-03/1.724066e-03、MLP delta 1.149935e-04）。**timing**：fused_kv **238.0 ms**（p68 233.1；prologue 101.919 / gemm 20.088 / rope 115.752；xmx_calls=2、rope_launches=2、launches=6）— **冇快**（+2.1%）；fused_mlp **386.6 ms**（p68 480.0；**−19.5%**；prologue 70.055 / gemm 46.559 / epilogue 269.430；xmx_calls=64、epilogue_launches=32、launches=128）— compact tile 有效但**只減 launch/slice 數，未改 kernel 內 lane0 串行**，所以 MLP 仍 ~387 ms、唔係 25 ms 級。resets 0→0、Oops/OOM/zombies 0→0、healthy 3→3、VRAM peak 859 MiB、host avail min 28,653 MiB、power peak 96 W、temp 44 °C；**無事故、無 retry、無第二 run/shape**。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 213）** | 由 `/tmp/xuan-xpu-p68b` copy → `/tmp/xuan-xpu-p69`；讀 p68 report/p68b patches/scripts；**唔 launch kernel** 確認 B70 runtime SLM cap；按 cap 選安全 R_t；rebuild native+ASan（`P68_OPT_TILE=1`）、ASan `--no-gpu` preflight/rehearse/reject；**一次** gated native R=64 run（新 tag `minharness_mlp_R64_p69_opt`、INT300+45 grace、單 process/queue/handle、VRAM<28 GiB、host RAM headroom、monitor/gate）；寫 `XPU_PORT_PHASE69.md`、`xpu/phase69/patches/`、`samples/p69_minharness/`；不 commit。 |
| **runtime SLM cap 查詢（唔 launch kernel）** | 新 probe `/tmp/xuan-xpu-p69/probe/devinfo.cpp`（`sycl::device::get_devices()` + `get_info<info::device::local_mem_size>()`；**冇 `sycl::queue`/冇 kernel/冇 memory**；icpx -fsycl -O2）→ **Intel(R) Arc(TM) Pro B70 Graphics：local_mem_size=131,072、max_work_group_size=1024、max_work_item_sizes=[1024,1024,1024]、sub_group_sizes 16 32**；CPU i5-13600K 262,144；UHD 770 65,536。harness 本身亦印 `queue device type: 3, max work-group size: 1024`。**→ 131,072 B/WG 確認**。 |
| **安全 R_t 選擇（保守）** | KV compact prologue **2,048 B/WG**：R_t=64 × 2,048 = **131,072 B = cap 剛好（0 餘量）** → 保守用 **`P69_KV_SLM_CAP=65536` ⇒ R_t=32 ⇒ SLM 65,536 B、2 tiles @ R=64**（prologue WI 32×256=8,192；RoPE WI 32×56=1,792；qkv GEMM 2 calls M=32）。MLP compact epilogue **58,368 B/WG**：cap 131,072 ≥ 116,736（**餘 14,336 B**）→ **R_t=2、32 tiles**（prologue/epilogue WI 2×256=512；fc1/fc2 GEMM 各 32 calls M=2；SLM prologue 2×2,048=4,096、epilogue 2×58,368=116,736）。**全部 launch ≤ 98,304 WI、≤ 131,072 B**。expected slices：KV 13→2（prologue/gemm/rope 各 13→2）、MLP 64→32（epilogue 64→32、GEMM 128→64）。 |
| **(a) p69 新 patch（safety only）** | `p69_dit_perf_opt_slm_cap.patch`（0de87048… → **8d561804c48ef49483df13011f21831a**）：`p69_env_slm_cap()`/`p69_slm_budget()`（`P69_KV_SLM_CAP`、`P69_MLP_SLM_CAP`，bytes；unset/0 = p68 行為）＋ `p69_device_slm_cap(q)`（`q.get_device().get_info<sycl::info::device::local_mem_size>()`；**`&q == nullptr` 的 `--no-gpu` reject-test 路徑回 `kMaxSlmBytes`**；try/catch fallback）＋ KV/MLP wrapper `slm_cap_hw = min(kMaxSlmBytes, local_mem_size)`、`slm_cap = p69_slm_budget(slm_cap_hw, env)` → `row_tile_for(..., slm_cap)` ＋ tile plan print 加 `slm_cap_hw= slm_cap_used= slm_total=`。**kernel / arithmetic / gate / ref / toggles 不變**；`xpu_i8_gemm.cpp` 6bbea47f…、harness ee648d32…、hpp 98eceb0e… 未改。 |
| **compile/link（icpx 2026.2.1 + dnnl 2026.1.1；`p69_build_minharness.sh`，flags 同 p68b）** | preflight rc=0、native rc=0、**0 errors / 0 warnings**（build logs 空檔）；native **5135cc52c21ef187314c072e82ed5c43**、preflight **b4d711db38997744c5472fb2c2ce4886**；src `dit_perf_opt.cpp` **8d561804…**（p68b 0de87048…）、hpp 98eceb0e…（未改）、harness ee648d32…（未改）、`xpu_i8_gemm.cpp` 6bbea47f…（未改）；native `__asan`=0、DeviceSanitizer=0；preflight `__asan`=**688**；`nm` → `T xpu_i8_gemm_bf16`（0x423e80）、`T xpu_i8_gemm_f32`（0x424a20）、`xpu_i8_gemm_stats`；`ldd \| grep -ci dnnl`=1。 |
| **ASan `--no-gpu` preflight（CPU only，無 queue/device）** | (a) `RROWS=1 SEQ=128 SP=128 LOG=logs/preflight_nogpu_R1_p69.log bash ./p69_preflight.sh` → **rc=0、wall 1.534 s**；ref_kv 155.4 ms、ref_mlp 309.4 ms；gate failures=0；log **e1976df7…**；無 ASan 報告。 (b) 同 binary + `P68_OPT_TILE=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`（--no-gpu）：**rc=0、wall 1.519 s**；`p66_profile=1 … 1 1`；log **a81c9e16…**。 (c) rehearse `RROWS=64 … REHEARSE=1 DUMP_ROWS=1` → **rc=0、wall 30.827 s**；`REHEARSE … kv tile=5 (…23552 B SLM/row…); mlp tile=1 (…72704 B SLM/row)`、bounds ok=1（p64 靜態 plan，唔知 opt env）；log **68ecf343…**。 (d) reject-test `--no-gpu --reject-test --R 1 --S 8` → **7/7 PASS、failures=0**；log **03689ecf…**。**註**：第一次 reject run 遇到 `SEGV in sycl::queue::get_device()`（reject-test 以 `*g_q` = null queue reference 直接傳給 wrapper，而新 device query 無條件 deref）；已加 `&q == nullptr` guard 後重跑 **7/7 PASS**（grep ASan 報告 0）。 |
| **B70 baseline（run 前）** | 08:30:26Z 手動：engine_resets=0、oops=0、oom=0、zombies=0、healthy=3、GPU util 0% / mem 228 MiB、power 58 W、temp 43 °C、avail 29,123 MiB；08:40:08Z：resets=0 oops=0 oom=0 zombies=0 healthy=3 avail 29,002 MiB、mem 228、power 58、temp 43、nodata=1、leftover p69 procs=0。**run gate baseline（08:40:14Z）**：resets=0 oops=0 oom=0 zombies=0 healthy=3 avail 29,062 MiB、GPU mem 415（xpu-smi max；min 228）、power 58、temp 43。**baseline clean → 允許跑。** |
| **正式 scripted gated run `minharness_mlp_R64_p69_opt`** | `cd /tmp/xuan-xpu-p69 && export P68_OPT_TILE=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 && bash ./p69_run_minharness.sh minharness_mlp_R64_p69_opt 300 64 0 128 128 0`（script 預設 `P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`；env_snapshot 284f3b2e… `P68_OPT_TILE=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072`）。08:40:14Z–08:40:18Z。**rc=0、wall 1.248865791 s、GATE: PASS、gate failures=0**。 |
| **run 結果（harness.log，md5 7a670858…）** | `fused_kv ok=1 err='' launches=6 wall_ms=237.973`、`fused_kv xmx=1 xmx_calls=2 xmx_rc=0 rope_launches=2 gemm_impl='jit:gemm:any'`、`fused_kv profile_ms prologue=101.919 gemm=20.088 rope=115.752`；`fused_mlp ok=1 err='' launches=128 wall_ms=386.637`、`fused_mlp xmx=1 xmx_calls=64 xmx_rc=0 epilogue_launches=32 gemm_impl='jit:gemm:any'`、`fused_mlp profile_ms prologue=70.055 gemm=46.559 epilogue=269.430`。ref_kv 23.071 ms、ref_mlp 45.934 ms、H2D 36.6 ms、memsets 0.7 ms、D2H qkv 0.5 ms、D2H delta 0.1 ms。**tile plan：**KV `rt=32 tiles=2 prologue_slm=2048 B/row prologue_wi=8192 rope_wi=1792 opt_tile=1 slm_cap_hw=131072 slm_cap_used=65536 slm_total=65536`；MLP `rt=2 tiles=32 prologue_slm=2048 B/row epilogue_slm=58368 B/row fc1_f32=1 opt_tile=1 slm_cap_hw=131072 slm_cap_used=131072 slm_total=116736`。 |
| **gate 值（harness.log）** | KV q **PASS** relL2 **2.908220e-03** / maxabs 1.562500e-02 / cos 0.99999578 / finite 1 / n=458752；KV k **PASS** **2.862497e-03** / 1.757812e-02 / 0.99999590 / 1 / n=7168；**KV v PASS 1.724066e-03** / 1.562500e-02 / 0.99999851 / 1 / n=7168；**MLP delta PASS 1.149935e-04** / 8.000000e+00 / 0.99999999 / 1 / n=5376。**逐位同 p67/p68 validated**。ALLROWS finite q=1 k=1 v=1 rows=64；ALLROWS finite delta=1 rows=64；all-rows nz q 458,751/458,752、k 458,751/458,752、v 458,747/458,752、delta 344,063/344,064。 |
| **monitor（0.5 s xpu-smi + host mem；4 samples；mon.log d1b4fb26…）** | 08:40:15.51Z 0% / 228 MiB / 59 W / 43 °C / 1200 MHz → 08:40:16.33Z 0% / 482 MiB（H2D）/ 58 W → **08:40:17.11Z util 100% / comp 100% / mem 859 MiB / power 91 avg（max 96，current 96）/ 44 °C / 2800 MHz** → 08:40:17.93Z 0% / 228 MiB / 62 → 60 W / 43 °C / 1600 MHz。VRAM peak **859 MiB** ≪ 28 GiB；power peak 96 W；temp peak 44 °C；host MemAvailable **min 28,653 MiB**（host_mem.log d3305b8d…；5 samples；baseline 29,037、收尾 28,891）。 |
| **health（跑後 gate.log after 08:40:17Z；手動 08:40:57Z、08:42:44Z）** | `RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`、healthy **3→3**；leftover p69 procs=0；GPU util 0%、mem **228 MiB**（收尾即回 idle）、power 58–59 W、temp 42–43 °C、1200 MHz、xpu-smi ps No data；uptime 3:46–3:48（同開機，無 reboot/poweroff）；`/tmp/xuan-xpu-p68`（src 1c7e84ce…、native b9bac7ee…）、`/tmp/xuan-xpu-p67`（src c565fe4d…）、`/tmp/xuan-xpu-p68b`（native 52261474…）未變；`/tmp/xuan-xpu-p69` 保留。**無事故；無 retry；無第二個 shape/run。** |
| **剩餘（Phase 70）** | kernel 內 lane0 並行化（compact prologue/epilogue 的 ConvRot butterfly 由 lane0 串行 → WG 並行；rowmax 由 lane0 掃 → WG/sub-group reduce 或 atomic）；RoPE kernel 平行化（116 ms 主因；p69 KV 50% 係 RoPE）；warm-up / M key（避免 M=32/2 冷啟 JIT 19.8/15.6/17.1 ms）；外鄉人 fast epilogue（R_t=64，1 KB SLM）/ oneDNN cache 比較；fused A/B vs dense/omni；R=8192 p10 end-to-end（p10 未 wire `P10_USE_FUSED_*`）；attention micro-opt（NIMNIM）；p50c/d/e；av-vd / video-vae-encode；B18/B19；phase51 patch。詳見 §6。 |

---

## 1. 背景 / 本階段目標（item 213）

- Phase 68（`XPU_PORT_PHASE68.md`）：唯一一次 gated native R=64 profiling run（`P66_PROFILE=1`）PASS；profiling 發現 oneDNN primitive cache 有命中（KV 13 calls 只 2 misses 17.059/11.718 ms、MLP 128 calls 只 2 misses 15.508/17.225 ms，其餘 hit 0.226/0.283/0.163 ms）；**主因係 SYCL row-level kernels**：KV prologue 85.089 ms（36.5%）＋ RoPE 116.526 ms（50.0%）＋ gemm 31.267 ms（13.4%）；MLP epilogue 338.314 ms（70.5%）＋ prologue 80.207 ms（16.7%）＋ gemm 60.823 ms（12.7%）。
- Phase 68 已做 p68b 靜態優化（default OFF `P68_OPT_TILE=1`）：compact prologue SLM **2,048 B/WG**、in-place-ConvRot compact epilogue SLM **58,368 B/WG**；compile 0/0、ASan `--no-gpu` rc=0、CPU host-device parity 0 int8 mismatch；**未上 GPU**。
- 本階段：確認 B70 runtime SLM cap（非 launch 的 device query）→ 選保守 R_t（KV 32；MLP 2）→ rebuild native+ASan + ASan no-gpu preflight → **一次** gated native R=64 run（新 tag，`P68_OPT_TILE=1`）→ 量 timing/launches/parity/health → 文件/patches/samples；不 commit。
- 安全規則（不變）：B70 開機、GPU idle、owner healthy；保持開機；**單 process/queue/handle**；timeout INT 300 + 45 s grace；VRAM <28 GiB；host RAM headroom；模型唯讀；不改 owner/系統/容器；不 commit；**任何 kernel launch ≤ 98,304 WI、SLM ≤ runtime cap（131,072 B）**；任何 segfault/timeout/reset(0→1)/Oops/OOM/SSH hang 立即停手、不 retry、不 sysfs reset、不 reboot/poweroff、不 kill owner 容器。

---

## 2. tree 準備與 runtime SLM cap 查詢（唔 launch kernel）

### 2.1 tree / scripts

- `/tmp/xuan-xpu-p69` = `cp -a /tmp/xuan-xpu-p68b`（B70；copy 後 md5 同 p68b：`dit_perf_opt.cpp` 0de87048…、hpp 98eceb0e…、harness ee648d32…、`xpu_i8_gemm.cpp` 6bbea47f…、native 52261474…）。**p68b / p68 / p67 tree 未改。**
- p69 scripts 由 p68b scripts 以 sed 改目錄/binary/tag 名生成，再手動加 P69 env（script diff 見 `xpu/phase69/patches/p69_*_script.patch`）：`p69_build_minharness.sh`（8a95f639… → **836645a6…**、2,964 B）、`p69_preflight.sh`（1df11d87… → **54e2fdac…**、1,190 B）、`p69_run_minharness.sh`（0b242d78… → **8acd7bcc…**、8,537 B）。build flags / timeout / monitor / gate / baseline 檢查不變；run script **`P68_OPT_TILE` 預設 1**、加 `P69_KV_SLM_CAP=${P69_KV_SLM_CAP:-65536}` / `P69_MLP_SLM_CAP=${P69_MLP_SLM_CAP:-131072}`、env_snapshot 加兩欄位、`ph69:` 行、`leftover p69 procs`。
- 新 probe：`/tmp/xuan-xpu-p69/probe/devinfo.cpp`（samples：`probe/devinfo.cpp` 4a31360e…）。

### 2.2 B70 runtime SLM cap（`./devinfo`，08:31Z；無 queue/無 kernel/無 memory）

```
device: 13th Gen Intel(R) Core(TM) i5-13600K | vendor=Intel(R) Corporation | is_cpu=1 is_gpu=0
  local_memory_size=262144 max_work_group_size=8192 max_work_item_sizes=[8192,8192,8192]
  sub_group_sizes: 4 8 16 32 64
device: Intel(R) Arc(TM) Pro B70 Graphics | vendor=Intel(R) Corporation | is_cpu=0 is_gpu=1
  local_memory_size=131072 max_work_group_size=1024 max_work_item_sizes=[1024,1024,1024]
  sub_group_sizes: 16 32
device: Intel(R) UHD Graphics 770 | vendor=Intel(R) Corporation | is_cpu=0 is_gpu=1
  local_memory_size=65536 max_work_group_size=512 max_work_item_sizes=[512,512,512]
  sub_group_sizes: 8 16 32
（B70 枚舉出兩個一樣的 B70 device：local_memory_size=131072 兩者）
```

- **B70 runtime `local_mem_size` = 131,072 B/WG（131 KiB）**，max WG 1024；harness 亦印 `queue device type: 3, max work-group size: 1024`。
- **查詢唔 launch kernel**：只 `sycl::device::get_devices()` + `get_info`，冇 `sycl::queue`、冇 kernel、冇 device memory、冇 device context 建立以外的操作（run rc=0，一瞬）。
- 註：`sycl::info::device::local_memory_size` 在此 oneAPI 2026.2.1 **不存在**（正確 key 係 `local_mem_size`）；`local_memory_type` 亦無。

### 2.3 安全 R_t 選擇（按實際 cap）

| kernel | 每 WG SLM | cap 下最大 R_t | 本階段選擇 | SLM/launch | WI/launch | tiles @ R=64 |
|---|---:|---:|---|---:|---:|---:|
| KV compact prologue | 2,048 B | 64（= 131,072/2,048，**剛好 cap、0 餘量**） | **R_t=32**（`P69_KV_SLM_CAP=65536`） | 32×2,048 = **65,536 B** | 32×256 = **8,192** | **2** |
| KV RoPE/gather | 0 | 1755（98,304/56） | 32（同 tile） | 0 | 32×56 = **1,792** | 2 |
| KV qkv GEMM (oneDNN) | — | — | M=32 | — | oneDNN 內部（非 SYCL WI） | 2 calls |
| MLP compact prologue | 2,048 B | 64 | 2（epilogue 限制） | 2×2,048 = 4,096 B | 2×256 = **512** | 32 |
| MLP compact epilogue | 58,368 B | 2（131,072/58,368 = 2；**116,736 ≤ 131,072，餘 14,336 B**） | **R_t=2**（`P69_MLP_SLM_CAP=131072`） | 2×58,368 = **116,736 B** | 2×256 = **512** | **32** |
| MLP fc1/fc2 GEMM | — | — | M=2 | — | oneDNN | 64 calls |

- **WI cap**：所有 launch ≤ 98,304 WI（KV 8,192 / 1,792；MLP 512）。**SLM**：全部 ≤ 131,072 B（KV 65,536；MLP 116,736）。**launch 數**：KV 6（2 prologue + 2 GEMM + 2 RoPE）vs p68 39；MLP 128（32 prologue + 32 fc1 + 32 epilogue + 32 fc2）vs p68 256。
- **點解唔用 KV R_t=64（1 tile）**：2,048×64 = 131,072 B **剛等於** runtime cap（driver 無保留/對齊餘量），一有隱藏保留就 out-of-resources；依任務指示「保守選 R_t=32（65,536B）或 cap 允許下 64」，選 32（0 risk、仲有 2 tiles）。**MLP R_t=2 保留**（116,736 B 有 14,336 B 餘量；cap 131,072 ≥ 116,736）。
- **fail-closed**：wrapper 仍以 `slm_cap` 為 gate（`slm_*_per_wg > slm_cap` → fail）；`rt == 0` → fail；`P69_*_SLM_CAP` 只會收緊、唔會放寬 `slm_cap_hw`。p67 路徑（`P68_OPT_TILE` unset）不變（SLM 公式同 p68b；`slm_cap_hw` 查詢對 p67 無影響，因為 p67 數值 23,552/115,712 ≤ 131,072，R_t 仍 5/1）。

---

## 3. build / ASan 預檢（p69 tree）

### 3.1 build（icpx 2026.2.1 + dnnl 2026.1.1；`p69_build_minharness.sh`）

| 項目 | 命令/結果 |
|---|---|
| ASan preflight build | `icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer -I include -I include/xpu_dit_perf_opt -I src src/xpu_p57_fused_small_test.cpp src/dit_perf_opt.cpp src/xpu_i8_gemm/xpu_i8_gemm.cpp -I $DNNL_INC -L $DNNL_LIB -ldnnl -Wl,-rpath,$DNNL_LIB -o bin/xpu_p69_minharness_preflight` → **rc=0、0 errors、0 warnings** |
| native build | 同命令去 sanitizer、`-O2 -g`、`-o bin/xpu_p69_minharness_native` → **rc=0、0 errors、0 warnings** |
| md5 | native **`5135cc52c21ef187314c072e82ed5c43`**、preflight **`b4d711db38997744c5472fb2c2ce4886`**；src `dit_perf_opt.cpp` **8d561804c48ef49483df13011f21831a**（p68b 0de87048…）、harness **ee648d32a7dae9cd036d9b1ec30d69b0**（未改）、hpp **98eceb0e6f09dc19edccc91cb3ee2fc1**（未改）、`xpu_i8_gemm.cpp` **6bbea47fa37c8d86cf7b27d06ea023ab**（未改）；build logs 空檔（0/0） |
| 非 ASan 確認 | native `nm \| grep -ci __asan`=**0**、`strings \| grep -ci DeviceSanitizer`=**0**；preflight `__asan`=**688** |
| 符號 | `nm -C` → `T xpu_i8_gemm_bf16`（0x423e80）、`T xpu_i8_gemm_f32`（0x424a20）、`T xpu_i8_gemm_stats`；`ldd \| grep -ci dnnl`=1 |
| patch 驗證 | `p69_dit_perf_opt_slm_cap.patch` 對 p68b `src/dit_perf_opt.cpp` `patch -p1 --dry-run` PASS、套用後 md5 = p69 tree md5（8d561804…） |
| 舊樹未改 | `/tmp/xuan-xpu-p68` src 1c7e84ce…/native b9bac7ee…、`/tmp/xuan-xpu-p67` src c565fe4d…、`/tmp/xuan-xpu-p68b` native 52261474…（同 p68 記錄） |

### 3.2 ASan `--no-gpu` preflight（CPU only，無 queue/device）

- (a) `RROWS=1 SEQ=128 SP=128 LOG=logs/preflight_nogpu_R1_p69.log bash ./p69_preflight.sh` → **rc=0、wall 1.534 s**；ref_kv ok=1 155.4 ms、ref_mlp ok=1 309.4 ms；`SUMMARY: gate failures=0`；log **e1976df7…**；無 ASan 報告。
- (b) 同 binary + `P68_OPT_TILE=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`（--no-gpu）：**rc=0、wall 1.519 s**；`[harness] profile p66_profile=1 p66_profile_verbose=1 p66_profile_main=1`；gate failures=0；log **a81c9e16…**（no-gpu 唔行 device 路徑，[P68PROF] 行只喺 GPU run 出現）。
- (c) rehearse `RROWS=64 SEQ=128 SP=128 REHEARSE=1 DUMP_ROWS=1` → **rc=0、wall 30.827 s**；`REHEARSE … kv tile=5 (prologue 256 WI + 23552 B SLM/row, RoPE 56 WI/row); mlp tile=1 (256 WI + 72704 B SLM/row)`（p64 靜態 plan，唔知 opt env）；`bounds ok=1`；gate failures=0；log **68ecf343…**。
- (d) reject-test `--no-gpu --reject-test --R 1 --S 8` → **7/7 PASS、failures=0**；log **03689ecf…**。
  - **注意（第一次 reject 遇 SEGV，已修）**：首次 reject run 在 `REJECT kv row_offset+R>Sp` 之後 `SEGV in sycl::queue::get_device()`（`dit_perf_opt.cpp:973`，null queue reference `*g_q`）。原因：新 `q.get_device().get_info<local_mem_size>()` 在 validation 之前、無條件 deref（reject-test 用 `*g_q`，`g_q == nullptr`）。**修法**：`p69_device_slm_cap(qref)` 先檢查 `reinterpret_cast<const void*>(&qref) == nullptr` → 回 `kMaxSlmBytes`（並加 try/catch）。重修後 reject **7/7 PASS**、R=1/rehearse 重跑 rc=0、無 ASan 報告。**呢個係 CPU/no-gpu harness 路徑問題（唔會影響 GPU run）；GPU 路徑 `g_q != nullptr`，device query 正常。**
- ASan 報告 grep `AddressSanitizer|ERROR:` → 0（4 個 log）。

---

## 4. 單次正式 scripted gated R=64 run（`minharness_mlp_R64_p69_opt`）— GATE PASS

### 4.1 命令與設定

```
cd /tmp/xuan-xpu-p69 && export P68_OPT_TILE=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072
bash ./p69_run_minharness.sh minharness_mlp_R64_p69_opt 300 64 0 128 128 0
```
內部：`timeout -k 45 --signal=INT 300 /tmp/xuan-xpu-p69/bin/xpu_p69_minharness_native --mlp --R 64 --mlp-blocks 0 --S 128 --Sp 128 --row-offset 0 --dump-rows > runs/minharness_mlp_R64_p69_opt/harness.log 2>&1`；env `P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1 P68_OPT_TILE=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072`（script 預設）；單 process / 單 queue（in-order）/ 單 handle；native binary；unbuffered stdout；08:40:14Z 啟動 → 08:40:18Z 結束（wall 1.248865791 s）；gate after 08:40:17Z。**只此一次**；`--mlp-blocks 0`；無其他 shape、無第二 run、無 retry。
- env_snapshot（md5 284f3b2e…）：bin md5 5135cc52…、src ee648d32…、module 8d561804…、hpp 98eceb0e…、`ASAN_OPTIONS=<unset>`、`P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1 P68_OPT_TILE=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 P66_SCALAR_GEMM=<unset> P67_F32_FC1_OUT=<unset>`、argv 如上、g++ 13.3.0、icpx 2026.2.1.20261118；`ph69:` 行。

### 4.2 結果（`runs/minharness_mlp_R64_p69_opt/harness.log`，md5 7a670858…；原文重點）

```
queue device: Intel(R) Arc(TM) Pro B70 Graphics
queue device type: 3, max work-group size: 1024
[STAGE] fused_kv device BEGIN (budget 60000 ms)
[P68PROF] kv tile plan: R=64 rt=32 tiles=2 prologue_slm=2048 B/row prologue_wi=8192 rope_wi=1792 opt_tile=1 slm_cap_hw=131072 slm_cap_used=65536 slm_total=65536
[P68PROF] kv gemm call tile=0 rows=32 M=32 K=5376 N=21504 call_ms=19.830 cache_hit=0 cache_miss=1 rc=0 impl='jit:gemm:any'
[P68PROF] kv gemm call tile=1 rows=32 M=32 K=5376 N=21504 call_ms=0.258 cache_hit=1 cache_miss=0 rc=0 impl='jit:gemm:any'
[P68PROF] kv wrapper_ms=237.966 stages_ms=237.760 prologue=101.919 gemm=20.088 rope=115.752 alloc_free=0.179 final_wait=0.002 other=0.025
fused_kv ok=1 err='' launches=6 wall_ms=237.973
fused_kv xmx=1 xmx_calls=2 xmx_rc=0 rope_launches=2 gemm_impl='jit:gemm:any'
fused_kv profile_ms prologue=101.919 gemm=20.088 rope=115.752
ALLROWS finite q=1 k=1 v=1 rows=64
KV q             relL2=2.908220e-03 maxabs=1.562500e-02 cos=0.99999578 finite=1 n=458752 gate=PASS
KV k             relL2=2.862497e-03 maxabs=1.757812e-02 cos=0.99999590 finite=1 n=7168 gate=PASS
KV v             relL2=1.724066e-03 maxabs=1.562500e-02 cos=0.99999851 finite=1 n=7168 gate=PASS
[STAGE] fused_mlp device BEGIN (budget 120000 ms)
[P68PROF] mlp tile plan: R=64 rt=2 tiles=32 prologue_slm=2048 B/row epilogue_slm=58368 B/row fc1_f32=1 opt_tile=1 slm_cap_hw=131072 slm_cap_used=131072 slm_total=116736
[P68PROF] mlp gemm call tile=0 kind=fc1 M=2 K=5376 N=28672 call_ms=15.565 cache_hit=0 cache_miss=1 rc=0 impl='jit:gemm:any'
[P68PROF] mlp gemm call tile=0 kind=fc2 M=2 K=14336 N=5376 call_ms=17.135 cache_hit=0 cache_miss=1 rc=0 impl='jit:gemm:any'
[P68PROF] mlp gemm call tile=1 kind=fc1 M=2 … call_ms=0.293 cache_hit=1 cache_miss=0 …
[P68PROF] mlp gemm call tile=1 kind=fc2 M=2 … call_ms=0.171 cache_hit=1 cache_miss=0 …
（tile2–31：fc1 hit 0.280–0.293 ms、fc2 hit 0.160–0.178 ms）
[P68PROF] mlp wrapper_ms=386.630 stages_ms=386.044 prologue=70.055 gemm=46.559 epilogue=269.430 alloc_free=0.481 final_wait=0.001 other=0.104
fused_mlp ok=1 err='' launches=128 wall_ms=386.637
fused_mlp xmx=1 xmx_calls=64 xmx_rc=0 epilogue_launches=32 gemm_impl='jit:gemm:any'
fused_mlp profile_ms prologue=70.055 gemm=46.559 epilogue=269.430
ALLROWS finite delta=1 rows=64
MLP delta        relL2=1.149935e-04 maxabs=8.000000e+00 cos=0.99999999 finite=1 n=5376 gate=PASS
RESULT R=64: kv[q k v] relL2 2.908220e-03 2.862497e-03 1.724066e-03 | mlp relL2 1.149935e-04 | model wall kv=238.0ms mlp=386.6ms ref_kv=23.1ms ref_mlp=45.9ms | finite q=1 k=1 v=1 mlp=1
SUMMARY: gate failures=0
```

### 4.3 per-stage 分解表（本次 run 實測 vs p68 profile）

**fused_kv（wrapper_ms=237.966；stage 總和 237.760 = 99.91%）**

| stage | p69 ms | % of wall | p68 ms | p69 vs p68 | 備註（per-tile） |
|---|---:|---:|---:|---:|---|
| prologue（compact；1 WG/row） | **101.919** | **42.82%** | 85.089 | **+16.830（+19.8%）** | **2 tiles × 50.96 ms/tile**（tile 32 rows × 256 WI；SLM 65,536 B；WI 8,192）；p68 13 tiles × 6.545 ms（5 rows）→ **每 tile 成本反而升**（32 rows 並行但 lane0 串行 per row 重算 ConvRot 兩次）；每 row ≈ 1.59 ms（p68 1.31 ms） |
| qkv GEMM（oneDNN/XMX `jit:gemm:any`，2 calls） | **20.088** | **8.44%** | 31.267 | **−11.179（−35.8%）** | tile0 M=32 **19.830 ms miss**；tile1 M=32 hit **0.258 ms**（p68：2 misses 28.777 + 11 hits 2.490）→ GEMM call 成本大降但新 M=32 冷啟一次 19.8 ms 係大頭 |
| RoPE/gather（`launch_qk_rmsnorm_rope_gather_tile`，2 launches） | **115.752** | **48.64%** | 116.526 | −0.774（−0.7%） | 2 × 57.88 ms/tile（32 rows × 56 heads = 1,792 WI；SLM 0）；**同 p68 幾乎一樣** → RoPE 唔係 launch 數問題，係 kernel 內每 WI 串行工作 |
| alloc/free | 0.179 | 0.08% | 0.120 | — | 3 malloc + 3 free（+ 2× d_rmax 256 B/launch 喺 compact prologue 內部 malloc/free，已包喺 prologue 時間） |
| final q.wait | 0.002 | 0.00% | 0.003 | — | — |
| other | 0.025 | 0.01% | 0.050 | — | — |

**fused_mlp（wrapper_ms=386.630；stage 總和 386.044 = 99.85%）**

| stage | p69 ms | % of wall | p68 ms | p69 vs p68 | 備註（per-tile） |
|---|---:|---:|---:|---:|---|
| prologue（compact；1 WG/row） | **70.055** | **18.12%** | 80.207 | **−10.152（−12.7%）** | **32 tiles × 2.189 ms/tile**（2 rows × 256 WI = 512 WI；SLM 4,096 B）；p68 64 tiles × 1.253 ms（1 row） |
| fc1 GEMM（`xpu_i8_gemm_f32`，M=2, K=5376, N=28672，32 calls） | **24.346** | 6.30% | 33.311 | −8.965（−26.9%） | 1 miss（tile0）**15.565 ms** + 31 hits（0.279–0.293，avg 0.2833 → 8.781 ms） |
| fc2 GEMM（`xpu_i8_gemm_bf16`，M=2, K=14336, N=5376，32 calls） | **22.219** | 5.75% | 27.516 | −5.297（−19.3%） | 1 miss（tile0）**17.135 ms** + 31 hits（0.160–0.178，avg 0.164 → 5.084 ms） |
| gemm 合計 | **46.559** | **12.04%** | 60.823 | **−14.264（−23.5%）** | 2 misses（32.700 = 70.2%）＋62 hits（13.865） |
| epilogue（SwiGLU+ConvRot+quant compact f32in；1 WG/row） | **269.430** | **69.69%** | 338.314 | **−68.884（−20.4%）** | **32 tiles × 8.420 ms/tile**（2 rows × 256 WI = 512 WI；SLM 116,736 B）；p68 64 tiles × 5.286 ms（1 row）→ 並行 2 rows 但每 tile 成本 1.59× → 2 rows/8.42 ms vs 1 row/5.29 ms = 每 row 4.21 vs 5.29 ms（−20%）**
| alloc/free（5 malloc + frees） | 0.481 | 0.12% | 0.498 | — | — |
| final q.wait | 0.001 | 0.00% | 0.001 | — | — |
| other | 0.104 | 0.03% | 0.170 | — | — |

> 註：gemm 分項 fc1/fc2 用 `[P68PROF] mlp gemm call … kind=` 行加總：fc1 = 15.565 + (0.280…0.293)×31 ≈ 24.40；fc2 = 17.135 + (0.160…0.178)×31 ≈ 22.16；總 46.56 = wrapper gemm 46.559 ✓。

### 4.4 gate / timing / launches 對照（p69 run vs p68 profile run vs p67 run）

| 項目 | p69（`minharness_mlp_R64_p69_opt`，`P68_OPT_TILE=1`，KV rt=32 / MLP rt=2） | p68 profile（`minharness_mlp_R64_p68_profile`，p67 路徑，KV rt=5 / MLP rt=1） | p67（`minharness_mlp_R64_p67`，p67 路徑） |
|---|---|---|---|
| rc | **0** | 0 | 0 |
| wall（timeout 計時） | **1.248865791 s** | 1.361455770 s | 1.316340797 s |
| SUMMARY gate failures | **0** | 0 | 0 |
| KV q / k / v relL2 | **2.908220e-03 / 2.862497e-03 / 1.724066e-03** | 同（逐位） | 同（逐位） |
| MLP delta relL2 | **1.149935e-04** | 同（逐位） | 同（逐位） |
| `fused_kv` | launches=**6** wall_ms=**237.973**；xmx_calls=**2** rc=0 rope=**2**；**prologue=101.919 gemm=20.088 rope=115.752** | launches=39 wall_ms=233.059；xmx_calls=13 rc=0 rope=13；prologue=85.089 gemm=31.267 rope=116.526 | launches=39 wall_ms=232.942；xmx_calls=13 rope=13 |
| `fused_mlp` | launches=**128** wall_ms=**386.637**；xmx_calls=**64** rc=0 epilogue=**32**；**prologue=70.055 gemm=46.559 epilogue=269.430** | launches=256 wall_ms=480.017；xmx_calls=128 rc=0 epilogue=64；prologue=80.207 gemm=60.823 epilogue=338.314 | launches=256 wall_ms=482.482；xmx_calls=128 epilogue=64 |
| ref_kv / ref_mlp | 23.071 ms / 45.934 ms | 23.037 / 45.864 | 23.155 / 46.048 |
| H2D / memsets / D2H qkv / D2H delta | 36.6 ms / 0.7 ms / 0.5 ms / 0.1 ms | 43.4 / 0.5 / 0.5 / 0.1 | 36.6 / 0.5 / 0.4 / 0.2 |
| ALLROWS finite | q=1 k=1 v=1 rows=64；delta=1 rows=64 | 同 | 同 |
| all-rows nz q/k/v/delta | 458,751/458,752；458,751/458,752；458,747/458,752；344,063/344,064 | 同 | 同 |
| gate.log | baseline 08:40:14Z → after 08:40:17Z；`RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`；healthy 3→3；avail_mib 29,062→28,896；after GPU mem 228、power 70 avg（max 70）、temp 43、util 0%；leftover p69 procs=0 | — | — |
| gate.log md5 | **7f75751f…** | f1fa9ba1… | f349d655… |
| rc.txt / wall.txt md5 | ccbcc4e4… / bdab663e… | ccbcc4e4… / 4e97078d… | — |

- **compact kernels 首次 GPU 驗證：parity 逐位同 p67/p68**（KV q/k/v 2.908220e-03、2.862497e-03、1.724066e-03；MLP delta 1.149935e-04；all-rows nz、maxabs/l2 同 p67 log 逐位相同）。→ **p68b 的 compact prologue（2,048 B/WG、atomic_ref fetch_max rowmax、每組重算 ConvRot）同 compact epilogue（in-place ConvRot、58,368 B/WG）喺 B70 GPU 上數值正確**。
- **timing**：fused_kv **237.973 vs 233.059（+2.1%）** — **冇快**；fused_mlp **386.637 vs 480.017（−19.5%）** — **快 19.5%**。
  - KV：prologue **101.919 vs 85.089（+19.8%）**（2 tiles × 50.96 ms；p68 13 tiles × 6.545 ms）、gemm **20.088 vs 31.267（−35.8%）**（1 miss M=32 19.830 + 1 hit 0.258）、rope **115.752 vs 116.526（−0.7%）**（2 × 57.88 ms；p68 13 × 8.964 ms）。→ **KV 冇快到**：RoPE 唔受 tile 影響（116 ms 不變）；prologue 反而每 tile 成本高（32 rows/tile 並行但 lane0 串行 per row，並行度唔夠／每 row 重算）；gemm 省 11 ms 但被 prologue +17 ms 抵銷。
  - MLP：prologue 70.055 vs 80.207（−12.7%；32 × 2.189 vs 64 × 1.253）、gemm 46.559 vs 60.823（−23.5%：2 misses 32.70 vs 32.73 同級 + hits 13.86 vs 28.09）、epilogue **269.430 vs 338.314（−20.4%；32 × 8.420 vs 64 × 5.286）**。→ **只減 launch/slice 數（64→32 tiles），每 tile 成本 1.59×（2 rows 並行但 lane0 串行主導）** → 每 row 4.21 vs 5.29 ms（−20%）。**遠未到 25 ms**。
- **WI/SLM 實測**（tile plan 行）：KV `rt=32 tiles=2 prologue_slm=2048 prologue_wi=8192 rope_wi=1792 slm_cap_hw=131072 slm_cap_used=65536 slm_total=65536`；MLP `rt=2 tiles=32 prologue_slm=2048 epilogue_slm=58368 fc1_f32=1 slm_cap_hw=131072 slm_cap_used=131072 slm_total=116736`。**全部 launch ≤ 98,304 WI、SLM ≤ 131,072 B（實際 runtime cap）。冇 out-of-resources、冇 launch fail。**
- **冇 retry、冇第二 run、冇其他 shape**（依規則：只 run 一次；gate PASS 後停止）。
- **predicted vs 實測**：p68 §7 預期 KV ~10–35 ms（prologue 1 tile 6–10 + RoPE 3,584 WI 10–30）→ 實測 KV 238 ms（prologue 102 + gemm 20 + rope 116）→ **預期未達**（RoPE 唔隨 WI 線性、prologue 每 tile 成本唔隨並行度降）。MLP 預期 ~250–270 ms（prologue 40 + gemm 61 + epilogue 169）→ 實測 386.6 ms（prologue 70 + gemm 47 + epilogue 269）→ **比預期慢 ~1.4×**（epilogue 269 vs 預期 169；prologue 70 vs 40；gemm 47 vs 61 好過預期）。**關鍵：compact kernels 冇改 kernel 內 lane0 串行（ConvRot butterfly、rowmax）→ 並行度靠 tile 數只能帶來 ~20% 改善。**

### 4.5 monitor（`runs/minharness_mlp_R64_p69_opt/mon.log` md5 d1b4fb26…；0.5 s 迴圈、4 samples）

| 時間（UTC） | GPU util % | Comp. Eng. % | GPU mem MiB | GPU power W | temp °C | freq MHz |
|---|---|---|---|---|---|---|
| 08:40:15.51 | 0 | 0 | 228 | 59 | 43 | 1200 |
| 08:40:16.33 | 0 | 0 | 482（H2D） | 58 | 43 | 1200 |
| 08:40:17.11 | **100** | **100** | **859** | **91**（avg 91，max 96，current 96） | 44 | 2800 |
| 08:40:17.93 | 0 | 0 | 228 | 60 | 43 | 1600 |

- **VRAM peak 859 MiB** ≪ 28 GiB target；gate after 讀數 228（收尾即回 idle）；host MemAvailable **min 28,653 MiB**（host_mem.log md5 d3305b8d…；5 samples；baseline 29,037、收尾 28,891）→ headroom 充足；power peak 96 W；temp peak 44 °C；freq 2800 MHz。

### 4.6 health（跑後 gate.log after 08:40:17Z；手動 08:40:57Z、08:42:44Z）

- `RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`、healthy **3→3**；leftover p69 procs=0；GPU util 0%、mem **228 MiB**、power 58–59 W、temp 42–43 °C、1200 MHz、xpu-smi ps No data；uptime 3:46–3:48（同 12:54 開機，無 reboot/poweroff）。
- `/tmp/xuan-xpu-p69` 保留（bin/xpu_p69_minharness_native 5135cc52…、preflight b4d711db…、runs/minharness_mlp_R64_p69_opt/*、logs/preflight_*_p69*.log、p69_*.sh、probe/devinfo）；`/tmp/xuan-xpu-p68`（src 1c7e84ce…/native b9bac7ee…）、`/tmp/xuan-xpu-p68b`（native 52261474…）、`/tmp/xuan-xpu-p67`（src c565fe4d…）未變。
- **無事故、無 retry、無第二 run/shape。**

---

## 5. 分析（實測意味住咩）

1. **SLM cap 確認**：B70 runtime `local_mem_size` = **131,072 B/WG**；KV R_t=64 compact prologue 2,048×64 = 131,072 B 剛好 cap（0 餘量）→ 保守 R_t=32（65,536 B）成功 launch（冇 out-of-resources）；MLP R_t=2（116,736 B）成功。→ Phase 70 可再考慮 R_t=64 KV（要承擔 exact-cap 風險；或者先加 1–2 KiB 保留量測試）。
2. **p68b compact kernels 數值正確**（GPU 首次驗證）：parity 逐位同 p67/p68；atomic_ref<float> fetch_max rowmax、每組重算 ConvRot、in-place ConvRot epilogue 全部在 B70 上正確。
3. **但 timing 收益有限（KV 冇快、MLP −19.5%）**：縮 tile 只係減少 launch/slice 數；**每個 tile 內的成本由 kernel 內 lane0 串行主導**（ConvRot butterfly 由 lid 0 做 O(g log g) 逐元素迴圈、rowmax 由 lid 0 掃 ffn / 每組原子 max）：bubble：p68 epilogue 5.286 ms per 1-row tile；p69 8.420 ms per 2-row tile = 4.21 ms/row（−20%）→ **並行 2 WG 但每 WG 時間唔變（5.29 → 8.42 for 2 rows 唔係 2×5.29 = 10.58，即少許並行 gain）**。KV prologue：p68 6.545 ms/5 rows = 1.31 ms/row；p69 50.96 ms/32 rows = 1.59 ms/row（**重算 ConvRot 兩次 + atomic max per group + per-row 32-row tile 的 SLM = 65.5 KiB → 2 WG/SLM occupancy 可能 1 WG/core**）→ 反而慢。**RoPE 116 ms 幾乎不變**（2 launches × 57.88 ms；1,792 WI/launch）：RoPE kernel 每 WI 做 q,k 2×128 迴圈＋rmsnorm＋rope；WI 數多但時間唔跌 → **kernel 內 double/loop 主導**，要改 kernel 本身。
4. **下一步（Phase 70）必須做 kernel 內並行化**（p68 已預告；本次實測證實）：
   - compact prologue：ConvRot butterfly 由 lane0 串行 → **WG 並行（log2(g)=8 stages，每 stage 256 WI 處理 pairs → group_barrier）**；rowmax 由 atomic per group → **WG/sub-group reduce**；**避免每組重算 ConvRot 兩次**（可考慮 rowbuf 一半 SLM？或每 WI 保存 convrot 值於暫存）。
   - compact epilogue：ConvRot in-place 同 rowmax lane0 掃（ffn 14,336）→ WG 並行 reduce；SwiGLU 已經 256 WI 並行。
   - RoPE kernel：`launch_qk_rmsnorm_rope_gather_tile`（1 WI per (row,head)，2×128 迴圈）→ 每 (row,head) 用多 WI（e.g. 4/8 WI）平行 head_dim；或 float/double 優化。
   - warm-up / M key：新 M 冷啟 JIT 係大頭（KV M=32 19.83 ms、MLP M=2 fc1 15.565 + fc2 17.135 = 32.7 ms）→ 一次 warm-up primitive（唔計入 timing）或一個固定 M 嘅 key（dynamic shape）可省 50 ms+。
   - 外鄉人 fast epilogue（R_t=64、~1 KB SLM）＋ oneDNN cache 比較；fused A/B vs dense/omni。
5. **風險/限制**：(a) 一次 run、冇 warm/cold 分開量（冷啟已包喺內）；(b) KV R_t=64 未試（exact cap 風險）；(c) 每 tile 成本非線性（lane0）；(d) 只剩 2 tiles 的 KV 令 gemm hit 只有 1 次（0.258 ms）而 miss 一次 19.83 ms（M=32 冷啟）——warm 後會係 ~10 ms 級？未量；(e) `--mlp-blocks 0`（單 call）。

---

## 6. 剩餘（Phase 70）

1. **kernel 內 lane0 並行化**（最優先；p68 §5.2 / p69 §5.4）：compact prologue ConvRot butterfly + rowmax WG 並行；compact epilogue ConvRot/rowmax WG 並行；RoPE kernel 並行化（head_dim 內多 WI / 移除 double）。
2. **warm-up / M key**：避免新 M 冷啟 JIT（本次 KV 19.83 ms、MLP 32.7 ms = 52.5 ms）；或 dynamic shape；或先 warm 一次 primitive 再量。
3. **R_t=64 KV（exact cap 131,072 B）** 測試（若 cap 允許；加 SLM 餘量測試）；或 R_t=16/8 比較。
4. **外鄉人 fast epilogue（R_t=64、~1 KB SLM）/ oneDNN cache 比較**：p68c（`P68_OPT_FAST`）已 port 但未上 GPU；與 p68b compact 比較。
5. **fused A/B vs dense/omni**；**R=8192 p10 end-to-end**（p10 未 wire `P10_USE_FUSED_*`；VRAM/weight-resident budget）。
6. **attention micro-opt（NIMNIM old sidecar）**、**p50c/d/e**、**av-vd / video-vae-encode GPU parity**、**B18/B19（owner 項）**、**phase51-integration.patch 對真 tree**。
7. **狀態**：B70 開機（uptime 3:48；同 12:54 開機）、GPU idle（util 0%、mem 228 MiB、power 58–59 W、temp 42–43 °C）、owner healthy 3、無 zombie、resets 0 / Oops 0 / OOM 0、`xpu-smi ps` No data；`/tmp/xuan-xpu-p69` 保留；`/tmp/xuan-xpu-p68`、`/tmp/xuan-xpu-p68b`、`/tmp/xuan-xpu-p67`、`/tmp/xuan-xpu-p66` 未改；worktree `xpu/phase69/patches/`、`samples/p69_minharness/`、`XPU_PORT_PHASE69.md`；**未 commit**。

---

## 7. 說明 / 評述

1. **本階段最重要成果**：用非 launch 的 device query 確認 B70 runtime SLM cap（131,072 B）→ 保守 R_t（KV 32 / MLP 2）→ p68b compact kernels **首次上 GPU 並 PASS**（gate failures 0、parity 逐位同 p67/p68、resets/Oops/OOM/zombies 0→0、healthy 3、VRAM 859 MiB、host avail min 28,653 MiB、power 96 W、temp 44 °C、無 retry/無第二 run）。
2. **實測 vs p68**：fused_kv 237.973 vs 233.059（+2.1%：prologue +19.8%、gemm −35.8%、RoPE −0.7% → 淨 +4.9 ms）；fused_mlp 386.637 vs 480.017（−19.5%：prologue −12.7%、gemm −23.5%、epilogue −20.4% → 淨 −93.4 ms）。**compact tile 有效（launch 數 KV 39→6、MLP 256→128；MLP −19.5%），但遠未達 25 ms 級**：主因係 kernel 內 lane0 串行（ConvRot butterfly、rowmax）＋ RoPE kernel 本身（116 ms 不變）＋ 新 M 冷啟 JIT。→ **Phase 70 必須改 kernel 內並行化 + warm-up/M key**。
3. **安全**：全程單 process/queue/handle、timeout INT300+45 grace、VRAM<28 GiB、1 次 run、無 retry、無第二 shape；KV R_t=64 exact-cap 風險已避開（R_t=32）；所有 launch ≤ 98,304 WI、SLM ≤ 131,072 B（實際 runtime cap）；冇 out-of-resources。
4. **限制**：一次 run、冇 warm/cold 分開；`--mlp-blocks 0` 單 call；reject-test SEGV 喺修 guard 之前（CPU/no-gpu 路徑；已修、7/7 PASS）；CPU host-device parity test 本次冇重跑（p68b 已做 0 int8 mismatch；本次 GPU parity 逐位相同）。

---

## 8. 檔案 / 交付

- 工作樹新增：
  - `XPU_PORT_PHASE69.md`（本檔）
  - `xpu/phase69/patches/`：`README.md`、`p69_dit_perf_opt_slm_cap.patch`、`p69_build_minharness_script.patch`、`p69_preflight_script.patch`、`p69_run_minharness_script.patch`
  - `samples/p69_minharness/tree/{dit_perf_opt.cpp 8d561804…, dit_perf_opt.hpp 98eceb0e…, xpu_p57_fused_small_test.cpp ee648d32…, xpu_i8_gemm.cpp 6bbea47f…}`
  - `samples/p69_minharness/scripts/{p69_build_minharness.sh 836645a6…, p69_preflight.sh 54e2fdac…, p69_run_minharness.sh 8acd7bcc…}`
  - `samples/p69_minharness/logs/{preflight_nogpu_R1_p69.log e1976df7…, preflight_nogpu_R1_p69_opt.log a81c9e16…, preflight_rehearse_R64_p69.log 68ecf343…, preflight_reject_R1_p69.log 03689ecf…, p69_run_driver_console.log 56d36541…, minharness_native_build.log（空）, minharness_preflight_build.log（空）}`
  - `samples/p69_minharness/runs/minharness_mlp_R64_p69_opt/{env_snapshot.txt 284f3b2e…, gate.log 7f75751f…, harness.log 7a670858…, host_mem.log d3305b8d…, mon.log d1b4fb26…, rc.txt ccbcc4e4…, wall.txt bdab663e…}`
  - `samples/p69_minharness/probe/devinfo.cpp 4a31360e…`
- B70：`/tmp/xuan-xpu-p69`（tree + `bin/xpu_p69_minharness_native 5135cc52…`、`bin/xpu_p69_minharness_preflight b4d711db…`、`runs/minharness_mlp_R64_p69_opt/*`、`logs/preflight_*_p69*.log`、`p69_*.sh`、`probe/devinfo.cpp`）保留；`/tmp/xuan-xpu-p68`、`/tmp/xuan-xpu-p68b`、`/tmp/xuan-xpu-p67`、`/tmp/xuan-xpu-p66`、`/tmp/p68t/*` 保留；p68/p68b/p67/p66 未改。
- bot-2/NIMNIM 原檔唯讀未改；owner venv / `~/h3-intel` / 系統套件 / 模型 / 容器未改；未 reboot/poweroff；未 commit；無私密資料。
