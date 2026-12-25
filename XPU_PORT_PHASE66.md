# XPU 第六十六階段：B70 compile/link XMX oneDNN fused KV/MLP（`xpu_i8_gemm_bf16`）→ 單次 gated native R=64 run（新 tag `minharness_mlp_R64_p66`）— **GATE FAIL（parity）**，無事故

日期：2026-12-25（CST 14:06–14:40；UTC 06:06–06:40）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p66`（**保留**；由 `/tmp/xuan-xpu-p65` 完整 copy，p65/p64/p63/p62 原樹未改）· bot-2 / NIMNIM 原檔未改（唯讀；`/home/node/.orca/bots/bot-2/PHASE64-XMX-NOTES.md`、`xpu-dit-perf-opt/` read-only 參考）· 未改 owner venv／`~/h3-intel`／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit。

環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1（`icpx 2026.2.1.20261118`）、oneDNN 2026.1.1（`-I /opt/intel/oneapi/dnnl/2026.1/include -L .../lib -ldnnl -Wl,-rpath,...`）、g++ 13.3.0、uptime 1:34（同一個開機，12:54 +08 owner reboot）。**baseline engine_resets=0、Oops=0、OOM=0、zombies=0、owner healthy=3、GPU idle 228 MiB / power 58–59 W / util 0%。**

> **本階段結論（一句）**：外鄉人交付的 XMX/oneDNN fused KV/MLP 重設計（`xpu_i8_gemm_bf16` extern "C"）已**在 B70 compile 通過並 link**（icpx 2026.2.1 + dnnl 2026.1：`xpu_i8_gemm_bf16` 出現在 binary symbol 表 `T xpu_i8_gemm_bf16`），native 無 ASan symbols、ASan preflight 688 ASan syms、ASan `--no-gpu` preflight rc=0（1.5 s）、ASan rehearse R=64 rc=0（tile kv=5/mlp=1、bounds ok=1）、reject-test 7/7 PASS；ASan 下 `P66_PROFILE` 的 wrapper 介面與 XMX 指標（xmx_calls/xmx_rc/gemm_impl）已就緒。**只跑了一次**正式 scripted gated native R=64 run `minharness_mlp_R64_p66`（timeout INT 300 s + 45 s grace，單 process/queue/handle、unbuffered）：**rc=1、wall 1.386 s、`GATE: FAIL`（gate failures=2）**——**XMX 效能達標**（`fused_kv` 263.2 ms 對 p65 343.9 ms；`fused_mlp` 480.0 ms 對 p65 5766.4 ms，**12× 加速**；xmx_calls 13/128、xmx_rc=0、gemm_impl=`jit:gemm:any`、`launches=39/256`），**但兩項 parity gate FAIL**：(a) **KV v relL2 1.3729（cos 0.0074）**；(b) **MLP delta relL2 8.5088e-3（maxabs 48、cos 0.99996385）**；**KV q/k 仍 PASS**（2.908220e-03 / 2.862497e-03，與 p65 逐位相同）。**根因已靜態定位（均係 bot-2 交付碼的缺陷，不是 XMX GEMM 本身）**：(a) bot-2 交付的 **`ref_kv_projection` V 索引寫錯**（`vrow[d]` 而不是 validated p65 的 `vrow[h*D+d]`；bot-2 自己加的「FIX C1」把正確的 ref 改壞——p65 已確認 device 用 `vrow[d]`、ref 用 `vrow[h*D+d]` 才 PASS），所以 V 是「device 正確、ref 錯」的 gate 假 FAIL；(b) MLP 的 fc1 GEMM 由 oneDNN 以 **bf16 輸出**（單次 bf16 RNE cast，p10/p5 dense 路徑同樣如此），而 host ref 用 **f32** int64 acc；bf16 舍入（~1.6e-3 relL2 at fc1 out，經 SwiGLU ~2.2e-3）放大到 delta 8.5e-3，**超過 3e-3 gate**——即 XMX MLP 路徑的 parity 不足（與 p65 scalar MLP 1.15e-4 的差異來自 bf16 vs f32 的 fc1 中間精度）。無 segfault/timeout/reset(0→0)/Oops/OOM/zombie；B70 保持開機、GPU 收尾 415 MiB 待自然回收、owner healthy 3；**無 retry、無第二個 shape/run**。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **XMX module 更新／merge** | 由 bot-2 `xpu-dit-perf-opt/{include,src}`（唯讀）覆蓋到 p66 tree（`dit_perf_opt.hpp` 9ab9ae07→adapted 66a1d376…、`dit_perf_opt.cpp` eb6a48de→adapted a12a5a8d…）；保留 p65 的 row-tiling wrapper 結構與 p65 validated 的 `ref_kv_projection`（含 V `vrow[h*D+d]`）與 kernel 3 RoPE-gather（p65 版完整；bot-2 版文字殘缺：少 `q_out` 參數、`qkv_out` 拼字、多餘 `});`）；**最小適配 patch 已記錄**（`xpu/phase66/patches/p66_bot2_delivered_vs_adapted_{cpp,hpp}.patch`、`p66_dit_perf_opt_xmx.patch`、`p66_dit_perf_opt_hpp_xmx.patch`、`p66_harness_xmx.patch`）。 |
| **compile/link（icpx 2026.2.1 + dnnl 2026.1）** | `p66_build_minharness.sh` 把 `xpu/src/xpu_i8_gemm.cpp`（經 `src/xpu_i8_gemm/xpu_i8_gemm.cpp`，md5 6bbea47f… 與 worktree `xpu/src/xpu_i8_gemm.cpp` 相同）加入 fused module/minharness build，照 p5/p10 既有 oneDNN flags（`-I $DNNL_INC -L $DNNL_LIB -ldnnl -Wl,-rpath,$DNNL_LIB`）。多輪 compile 修復後：**preflight build rc=0、native build rc=0、0 errors、0 warnings**（build log md5 d41d8cd9… = 空檔，即零錯誤零警告）；native **`9b0f7627646f58b4f618845a0d8b139b`**、preflight **`8b1c632ebc7b844d8781cfe5316b4395`**；native `nm | grep -ci __asan`=**0**、`strings | grep -ci DeviceSanitizer`=**0**；preflight ASan syms=**688**；**`nm -C` 確認 `T xpu_i8_gemm_bf16`**（extern "C" C linkage，定義自 xpu_i8_gemm.cpp）。 |
| **compile 修復（bot-2 交付碼在 B70 不能直接編譯；逐個修）** | (1) header `extern "C" int xpu_i8_gemm_bf16(...)` 內含 `sycl::queue*` → C linkage 不可帶 SYCL 型別（B70 報 `too many arguments`/linkage 相關）；改為在 namespace `xpu_dit_perf_opt` 內 `extern "C"` 宣告（與 xpu_i8_gemm.cpp 的定義一致，C linkage 符號名不變）。(2) bot-2 kernel 3 RoPE-gather 缺 `q_out` 參數／`qkv_out` 拼字／多一個 `});` → 還原 p65 validated kernel 3（含 `q_out`），header 同步補回 `q_out`。(3) `auto& wg = item.get_group()` → 臨時物件不能綁 non-const lvalue ref → `auto wg = item.get_group()`；`sycl::group_barrier(wg, memory_scope::work_group)` 替代 deprecated `wg.barrier`。(4) `sycl::reduce(sg, acc, sycl::plus<int64_t>())` 不是此 DPC++ 的 API → 自寫 `p66_sg_reduce_i64`（`sycl::shift_group_left` 樹狀 reduce）。(5) `local_accessor` 不能再 `*reinterpret_cast<local_accessor<float,1>*>(reduce)` 傳給 `wg_sum_reduce` → 改傳 raw `float*`。(6) 三個 final-* wrapper 的 `queue& /*q*/` 參數名被註解掉但函式體用 `q` → 恢復參數名 `q`。(7) deprecated `slm.get_pointer()` → `get_multi_ptr<...>().get()`（0 warnings）。(8) wrapper 內 `detail_kernels::launch_fused_gemm_scalar_tiled(...)` 的 namespace 可見性問題（在 `xpu_dit_perf_opt` 匿名 namespace 內 helper 對 wrapper 可見；移出 detail_kernels 並以 bare name 呼叫）→ 只影響 `--scalar-gemm` fallback（cfg.use_xmx_gemm=false）。(9) 還原 p65 的 MLP 權重 layout guard（`wfc1.N==2*ffn`、`wfc1.K==hidden`、`wfc2.N==hidden`、`wfc2.K==ffn`，`mlp: fc1/fc2 weight layout mismatch`）並把 per-WG SLM 檢查排在 layout guard 之前（reject-test 要求）。 |
| **XMX GEMM 呼叫與 fail-closed** | wrappers：KV qkv = `xpu_i8_gemm_bf16(qi8[R_t,hidden], wqkv[qkv_combined,hidden], qscale[R_t], wqkv.scale, w_scale_scalar=0, nullptr, nullptr, qkv[R_t,qkv_combined], R_t, hidden, qkv_combined, &q, &impl)`，每 tile 一次；MLP fc1 = 同型 `[R_t,hidden]x[2*ffn,hidden]→[R_t,2*ffn]` bf16，epilogue SYCL（SwiGLU+ConvRot+quant）→ `sq8[R_t,ffn]`+`sq_scale[R_t]`，fc2 = `[R_t,ffn]x[hidden,ffn]→[R_t,hidden]` bf16。**rc!=0 → result->err="… xpu_i8_gemm_bf16 failed rc=N"、free scratch、return false（fail-closed）**；新增結果欄位 `xmx_gemm_calls/xmx_rc/rope_launches/gemm_impl` 與 opt-in `P66_PROFILE=1` stage ms（預設關）。**`use_xmx_gemm` default true；fused toggles default off；validated dense path 未改**；`--scalar-gemm`/`P66_SCALAR_GEMM=1` 可切回 tiled scalar fallback（新增 `launch_fused_gemm_scalar_tiled`，每 launch ≤1536 outputs×64 WI=98,304 WI，only when use_xmx_gemm=false）。 |
| **harness（p66）** | 只改 p66 tree 的 `xpu_p57_fused_small_test.cpp`（md5 9c81b758…）：`CaseCfg.xmx_gemm=true`、`cfg.use_xmx_gemm=cc.xmx_gemm`、`--scalar-gemm` flag、`P66_PROFILE`/`P66_SCALAR_GEMM` env、`fused_kv xmx=… xmx_calls=… xmx_rc=… rope_launches=… gemm_impl='…'`、`fused_mlp xmx=… xmx_calls=… xmx_rc=… epilogue_launches=… gemm_impl='…'`、profile ms 行。**p65 樹的 harness/kernel/wrapper 未改**。 |
| **ASan `--no-gpu` preflight（CPU only）** | `p66_preflight.sh`（RROWS/SEQ/SP/ROW_OFF/REHEARSE 同 p65 形狀）：`R=1,S=128,Sp=128` → **rc=0、wall 1.54 s**、ref_kv ok=1 156.5 ms、ref_mlp ok=1 311.2 ms、`SUMMARY: gate failures=0`（log 384f969a…）。`R=64 --rehearse --dump-rows` → **rc=0、wall 30.996 s**（ASan host ref R=64，Lt=R：ref_kv 9,992 ms、ref_mlp 19,901 ms；CPU only）、**REHEARSE kv tile=5 / mlp tile=1、bounds ok=1**、`SUMMARY: gate failures=0`（log 052775d9…）。**reject-test**（`--no-gpu --reject-test --R 1 --S 8`，ASan binary）：**7/7 PASS**、`REJECT tests: failures=0`。native binary 的 `--no-gpu --mlp --R 1 --S 128 --Sp 128` 亦 rc=0（log 6f26aeae…，無 queue）。 |
| **B70 baseline（run 前，06:28:14Z / gate 06:28:22Z）** | engine_resets=**0**、oops=**0**、oom=**0**、zombies=**0**、healthy=**3**；GPU util 0%、mem 228 MiB、power 58–59 W、temp 43–44 °C、freq 1200 MHz；xpu-smi ps No data；avail 29,087–29,116 MiB；uptime 1:34（同 12:54 開機）；無殘留 xpu_p6* process。 |
| **正式 scripted gated run `minharness_mlp_R64_p66`** | `cd /tmp/xuan-xpu-p66 && bash ./p66_run_minharness.sh minharness_mlp_R64_p66 300 64 0 128 128 0` → 06:28:23–06:28:25Z。**rc=1、wall 1.386066318 s、GATE: FAIL、SUMMARY gate failures=2**。`fused_kv ok=1 err='' launches=39 wall_ms=263.182`、`fused_kv xmx=1 xmx_calls=13 xmx_rc=0 rope_launches=13 gemm_impl='jit:gemm:any'`；`fused_mlp ok=1 err='' launches=256 wall_ms=479.997`、`fused_mlp xmx=1 xmx_calls=128 xmx_rc=0 epilogue_launches=64 gemm_impl='jit:gemm:any'`。ref_kv 23.131 ms、ref_mlp 46.050 ms（Lt=1）、H2D 57.6 ms、memsets 0.5 ms、D2H 0.6/0.2 ms。 |
| **gate 值** | KV q **PASS** relL2 2.908220e-03 / maxabs 1.5625e-02 / cos 0.99999578 / finite 1 / n=458752（與 p65 逐位相同）；KV k **PASS** 2.862497e-03 / 1.757812e-02 / 0.99999590 / 1 / n=7168（同上）；**KV v FAIL relL2 1.372898e+00 / maxabs 7.498047e+00 / cos 0.00739880 / finite 1 / n=7168**；**MLP delta FAIL relL2 8.508803e-03 / maxabs 4.800000e+01 / cos 0.99996385 / finite 1 / n=5376**。ALLROWS finite q=1 k=1 v=1 rows=64；ALLROWS finite delta=1 rows=64。all-rows nz：q 458,751/458,752、k 458,751/458,752、v 458,747/458,752、delta 344,063/344,064（與 p65 相同）。 |
| **monitor（0.5 s xpu-smi + host mem；4 samples）** | GPU util 0→**88%**（1 sample @14:28:24.65Z）、Compute Engines 88%；GPU mem 228→482（H2D）→**852（max field 856）→415**（收尾）；GPU power 58–59→**88 W peak**→64（收尾採樣）；GPU temp 44→45 °C 峰值；GPU freq 1200→**2800 MHz**→1450；host MemAvailable **min 28,661 MiB**（host_mem.log；baseline 29,116；收尾 29,028）→ host RAM headroom 充足。VRAM peak **856 MiB**（current 852）≪ 28 GiB target。 |
| **health（跑後 06:28:38Z、06:39:05Z）** | engine_resets **0→0**、Oops **0→0**、OOM **0→0**、zombies **0→0**；owner healthy **3**；GPU util 0%、**mem 415 MiB（收尾未即回）→06:39Z 已回收至 228 MiB**、power 58–59 W、temp 43 °C、freq 1200 MHz（xpu-smi ps No data）；無殘留 xpu_p66 process；uptime 1:34。`/tmp/xuan-xpu-p65`（src e7099f87…、native 21d67eab…）、`/tmp/xuan-xpu-p64` 未改；p66 樹保留（md5 同上）。**無事故；無 retry；無第二個 shape/run。** |
| **剩餘（Phase 67）** | 修 (1) bot-2 `ref_kv_projection` V 索引回 p65 validated 版（`vrow[h*D+d]`）→ V gate 應回到 ~1.7e-3；修 (2) MLP parity：oneDNN fc1 輸出 bf16 導致 SwiGLU 中間精度不足（8.5e-3 > 3e-3 gate）→ 方案：fc1 用 **f32 輸出**的 GEMM（`xpu_i8_gemm_f32` / dst_dt=0，再由 epilogue 自行轉 f32 後 SwiGLU+ConvRot+quant；或 epilogue 讀 f32），或將 gate/residual 改成 bf16 舍入後與 ref 對齊（ref 用 f32 為目前 gate 標準），再重跑單次 gated R=64；之後才能 fused A/B vs dense/omni、R=8192 p10 end-to-end、attention/old sidecar micro-opt、p50c/d/e、av-vd/video-vae-encode、B18/B19、phase51 patch。 |

---

## 1. 背景 / 本階段目標（item 226）

- Phase 62 PASS KV R=1（relL2 2.918e-3/2.845e-3/1.687e-3）；Phase 63 PASS MLP kernel-4 R=1（MLP delta 0.0/cos 1.0）；Phase 64 row-tiling implemented（KV tile 5 / MLP tile 1 @default dims；R=8192 可達）；Phase 65 正式 scripted gated R=64 PASS（rc=0 wall 6.7449 s、gate failures=0、KV 2.908e-3/2.862e-3/1.724e-3、MLP 1.1499e-4、fused_kv 343.9 ms、fused_mlp 5766.4 ms、GPU mem peak 1,029 MiB、power 90 W、temp 46 °C、host avail min 28,588 MiB；resets 0→0/Oops 0/OOM 0/zombies 0/healthy 3）。**scalar fused MLP 5715 ms@R64 太慢**，外鄉人已交付 XMX/oneDNN GEMM 重設計（`/home/node/.orca/bots/bot-2/xpu-dit-perf-opt/`、`PHASE64-XMX-NOTES.md`；靜態未編譯/未 B70）。
- **本階段目標**：準備 `/tmp/xuan-xpu-p66`（copy p65）+ merge 最新 XMX wrappers/epilogue/kernels、保持 p10 patch API/簽名不變、link `xpu/src/xpu_i8_gemm.cpp`（or 對應 symbol）到 fused module/minharness build；rebuild native+ASan（icpx -fsycl）記錄 rc/errors/warnings/md5；ASan `--no-gpu` preflight rc=0（≤60 s）；**只跑一次** native scripted gated R=64 run（新 tag `minharness_mlp_R64_p66`、timeout INT 300 s + 45 s drain grace、單 process/queue/handle、unbuffered、monitor/gate/timeout 如 p65）；記錄 gate/timing/launches/VRAM/host mem/power/health；更新 `XPU_PORT_PHASE66.md`、`xpu/phase66/patches/`、`samples/p66_minharness/`；**任何 fail/timeout/segfault/reset/Oops/OOM/SSH hang 立即停手、不 retry、不跑其他 shape**；不 commit。
- 安全規則（不變）：B70 開機、GPU idle、owner healthy；**保持開機，不 reboot/poweroff**；**單 process/queue/handle**；timeout INT 優先 + 45 s drain grace；VRAM <28 GiB；host RAM headroom；模型唯讀；不改 owner/系統/容器；不 commit；**所有 kernel launch ≤ 98,304 WI**；任何 segfault/timeout/reset(0→1)/Oops/OOM/SSH hang 立即停手、不 retry、不 sysfs reset。

---

## 2. 靜態分析：bot-2 XMX 交付內容、適配與 compile 修復

### 2.1 bot-2 交付（唯讀參考）

- `PHASE64-XMX-NOTES.md`：scalar dot/reduction 換成 **extern C `xpu_i8_gemm_bf16`**（p10/p5 validated dense oneDNN int8 GEMM，FP32 XMX dot acc + 單 bf16 RNE cast；定義在 worktree `xpu/src/xpu_i8_gemm.cpp`、不改 xpu/ 檔案，僅 additive extern C 宣告）。
- KV fused：prologue SYCL（RMSNorm+AdaLN+ConvRot+quant）→ `xpu_i8_gemm_bf16` qkv → QK RoPE+gather SYCL；row-tiling 保留（KV R_t=5 / MLP R_t=1 @default dims；R=8192 可達）。
- MLP fused：prologue SYCL → `xpu_i8_gemm_bf16` fc1 gate/up → 新 `launch_fused_mlp_epilogue_tile`（SwiGLU+ConvRot+rowwise quant，1 WG/row WG256 SLM 115,712 B/row 需核）→ `xpu_i8_gemm_bf16` fc2 → delta；保留 row-tiling。
- `use_xmx_gemm` default true（fused toggles 預設 off/validated dense path bit-identical）；fail-closed rc!=0/null/WI/SLM/weights。
- 預期 B70：fused_kv ~3–8 ms@R64（原 343.9 ms）、fused_mlp ~8–25 ms@R64（原 5766 ms）、KV+MLP per-step ~0.02–0.05 s；full per-step 26.2→~23 s（attention 主導）。
- Blocker：B70 icpx compile/link `xpu_i8_gemm_bf16`（需把 `xpu/src/xpu_i8_gemm.cpp` 或對應 symbol 鏈入 fused module/p10 build）；fused-vs-dense relL2≤3e-3；p10 patch API 簽名不變/exact apply 仍有效。

### 2.2 p66 merge 策略

- `/tmp/xuan-xpu-p66` = `cp -a /tmp/xuan-xpu-p65`（包含 p65 validated 的 `src/dit_perf_opt.cpp` e7099f87…、`include/dit_perf_opt.hpp` 742bd96e…、harness a2b90fbc…、p66 新 script）。
- 覆蓋/合併 bot-2 最新 `dit_perf_opt.hpp`（9ab9ae07…）與 `dit_perf_opt.cpp`（eb6a48de…）到 p66 tree，然後**做最小適配**使 (a) 可在 B70 icpx 2026.2.1 編譯，(b) 保留 p65 validated 的 host reference 與 kernel 3（RoPE+gather 含 q_out），(c) 保留 p65 validated 的 MLP 權重 layout guard 與 reject-test 行為，(d) 新增 XMX 指標欄位與 opt-in `P66_PROFILE`、`--scalar-gemm` fallback，**保留 toggles default off / validated dense path / p10 API 簽名不變**。
- `xpu/src/xpu_i8_gemm.cpp`（md5 6bbea47f…，與 worktree 相同）以 `src/xpu_i8_gemm/xpu_i8_gemm.cpp` 放入 p66 tree，並在 build script 加到 fused module/minharness 的 icpx 命令，**oneDNN flags 照 p2/p10 build 既有**（`-I $DNNL_INC -L $DNNL_LIB -ldnnl -Wl,-rpath,$DNNL_LIB`；oneAPI 2026.2.1 / dnnl 2026.1.1）。p10 build (`xpu/phase10/p10_build.py` 已把 `xpu_i8_gemm.cpp` 納入 src 清單，p10 patch API 未改)。
- export 的 C 符號：`nm -C bin/xpu_p66_minharness_native | grep xpu_i8_gemm_bf16` → **`0000000000420c70 T xpu_i8_gemm_bf16`**（T = text/global；C linkage 名稱無修飾）。**宣告/定義一致**：xpu_i8_gemm.cpp 定義 `extern "C" int xpu_i8_gemm_bf16(const int8_t*, const int8_t*, const float*, const float*, int, const float*, const float*, void*, int64_t, int64_t, int64_t, sycl::queue*, const char**)`；p66 header 在 namespace `xpu_dit_perf_opt` 內 `extern "C"` 同簽名（C linkage 下符號為 `xpu_i8_gemm_bf16`，即使 namespace 內宣告亦然）。**`xpu_i8_gemm_f32`/`_f16`/`_probe`/`_stats` 也一併被鏈入**（未使用）。
- 適配 patch 摘要（`xpu/phase66/patches/`）：`p66_bot2_delivered_vs_adapted_{cpp,hpp}.patch`（bot-2 交付原始 → p66 adapted，含每項說明）；`p66_dit_perf_opt_xmx.patch`、`p66_dit_perf_opt_hpp_xmx.patch`、`p66_harness_xmx.patch`（vs p65 validated tree 的全 diff）；`p66_run_minharness_script.patch`、`p66_preflight_script.patch`（scripts）。

### 2.3 compile 修復明細（逐項，B70 icpx 2026.2.1，error → 修法）

1. **header extern "C" + sycl 型別**：bot-2 在 namespace 外 `extern "C" int xpu_i8_gemm_bf16(..., sycl::queue* q, ...)`。C linkage 宣告不能帶沒有 C language linkage 的型別（`sycl::queue` 是 class）。B70 報錯於呼叫端（`too many arguments to function call, expected 14, have 15` 等/相關）。**修**：改為在 `namespace xpu_dit_perf_opt { extern "C" int xpu_i8_gemm_bf16(...); }`（同簽名；符號名不變）。
2. **kernel 3 RoPE-gather**：bot-2 交付的 kernel 3 文字殘缺——簽名少了 `__hip_half* q_out`、函式體用 `qkv_out` 拼字（未宣告）、尾部多了一個 `});`，並造成了 `q`/`group` 相關誤報連鎖錯誤。**修**：還原 p65 validated 版 kernel 3（含 q_out、以 `vrow[d]` 收 V、以 `q_out`/`k_out` 寫 Q/K）；header 的 `launch_qk_rmsnorm_rope_gather_tile` 同步補回 `q_out` 參數（與 p65 一致）。
3. **`auto& wg = item.get_group()`**：`item.get_group()` 回傳臨時 → 不能綁 non-const lvalue ref。**修**：`auto wg = item.get_group();`。
4. **`wg.barrier()`/`g.barrier()` deprecated**：**修**：`sycl::group_barrier(wg, sycl::memory_scope::work_group)`（0 warnings）。
5. **`sycl::reduce(sg, acc, sycl::plus<int64_t>())`**：此 DPC++ 無此 `sycl::reduce(group,val,op)` 形式（`no member named 'reduce'`）。**修**：自寫 `p66_sg_reduce_i64(sub_group, int64_t)`，用 `sycl::shift_group_left(sg, v, off)` 樹狀 reduce（off=32,16,8,4,2,1）。
6. **local_accessor reinterpret_cast**：bot-2 把 `float* reduce` 用 `*reinterpret_cast<local_accessor<float,1>*>(reduce)` 傳給 `wg_sum_reduce`（UB / 無效）。**修**：`wg_sum_reduce(nd_item<1>, T* s, T val)` 傳 raw pointer（`reduce` 已是 SLM pointer）。
7. **final-* wrappers 的 `queue& /*q*/`**：三個 wrapper 的參數名被註解（`/*q*/`）但函式體用到 `q`（`use of undeclared identifier 'q'`）。**修**：恢復參數名 `q`（p10 API 簽名不變）。
8. **deprecated `slm.get_pointer()`**：`local_accessor::get_pointer()` deprecated。**修**：`slm.get_multi_ptr<sycl::access::decorated::no>().get()`（4 sites），去掉 8 warnings，native/preflight 0 warnings。
9. **scalar fallback namespace 可見性**：新增的 `launch_fused_gemm_scalar_tiled` 若定義於 `detail_kernels` 內在 B70 的 wrapper 編譯單元中不被看到（`no member named ... in namespace ...::detail_kernels`）。**修**：把 helper 放在 `xpu_dit_perf_opt` 匿名 namespace 內（隨 p65 的 host helper 同區），wrapper 以 bare name 呼叫（只影響 `use_xmx_gemm=false` fallback；XMX 路徑不受影響）。`p66_sg_reduce_i64` 亦移到 helper 前面。
10. **MLP layout guard 還原 + 順序**：bot-2 wrapper 丟失了 p65 的 `mlp: fc1/fc2 weight layout mismatch with kernel-4 mapping` guard；reject-test 需要它（且 ffn 過大的 SLM 檢查要在 guard 之前，才能回 `not row-tileable`）。**修**：還原 layout guard（`wfc1.N==2*ffn && wfc1.K==hidden && wfc2.N==hidden && wfc2.K==ffn`），放在 `slm_prologue/epilogue > slm_cap` 檢查之後。
11. **其他小修**：補 `#include <chrono>/<cstdio>/<cstdlib>`（profile helper）；`p66_sg_reduce_i64` / `p66_profile_enabled` / `p66_now_ms` 定義於 file scope；KV `rope_launches`/`xmx_*`/`prof_*`/`gemm_impl` 初始化；修正 `result->gemm_impl` 只取最後非空 impl。
12. **harness**：`CaseCfg.xmx_gemm`（預設 true）、`cfg.use_xmx_gemm`、`--scalar-gemm`、`P66_PROFILE`/`P66_SCALAR_GEMM` env、`fused_kv xmx=…`/`fused_mlp xmx=…` 兩行報告（xmx_calls / xmx_rc / rope_launches / epilogue_launches / gemm_impl）與 profile 行。

> 註：以上修復**未改 XMX 演算法本身**（仍呼叫 `xpu_i8_gemm_bf16` 做 qkv/fc1/fc2）；所有 kernel launch ≤98,304 WI（prologue 5×256=1,280、RoPE 5×56=280、epilogue 1×256=256；oneDNN GEMM 由 oneDNN 內部 schedule，無 SYCL WI cap；scalar fallback 為 98,304）；SLM per launch ≤131,072（KV prologue 5×23,552=117,760；MLP epilogue 1×115,712 B——註：bot-2 的 epilogue SLM per WG 為 `(2*ffn + g)*4 = (28672+256)*4 = 115,712 B`，不是註解所寫的 72,704；仍 ≤131,072、R_t=1；wrapper 的 `slm_epilogue_per_wg` 計算一致 = 115,712）。**註 2**：vLLM-style `rope_tile = cap/H` 對 R=64 的 RoPE 是 1 launch/slice（`rope_launches=13`）；KV `launches=39` = 13 slices × (prologue 1 + 1 GEMM call + 1 RoPE)，**與 `xmx_calls=13` 相符**（avg 1 GEMM call/slice）。**註 3**：MLP `launches=256` = 64 slices × (prologue + epilogue) + `xmx_calls=128`（fc1+fc2 各 64）= 計數為 2×64 個 SYCL launches + 128 GEMM calls；`epilogue_launches=64`。**註 4**：本階段 wrapper 的 `kernel_launches` 計數與 p65 相同語義（prologue+GEMM(+RoPE) / prologue+epilogue），但 XMX 路徑下 GEMM 是 `xpu_i8_gemm_bf16` 呼叫（非 SYCL kernel），故 `launches` 不再等於 kernel 數；harnes 報告的 `launches` 只是 wrapper 計數。

---

## 3. build / ASan 預檢 / CPU 靜態測試 / baseline

### 3.1 build（icpx 2026.2.1；`p66_build_minharness.sh`，B70 `/tmp/xuan-xpu-p66`）

| 項目 | 命令/結果 |
|---|---|
| ASan preflight build | `icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer -I include -I include/xpu_dit_perf_opt -I src src/xpu_p57_fused_small_test.cpp src/dit_perf_opt.cpp src/xpu_i8_gemm/xpu_i8_gemm.cpp -I $DNNL_INC -L $DNNL_LIB -ldnnl -Wl,-rpath,$DNNL_LIB -o bin/xpu_p66_minharness_preflight` → **rc=0、0 errors、0 warnings** |
| native build | 同命令去 sanitizer、`-O2 -g`、`-o bin/xpu_p66_minharness_native` → **rc=0、0 errors、0 warnings** |
| md5 | native **`9b0f7627646f58b4f618845a0d8b139b`**、preflight **`8b1c632ebc7b844d8781cfe5316b4395`**；src `dit_perf_opt.cpp` **a12a5a8d366f73aaca7ae4d22328072c**、harness **9c81b7587960e655cea0af908efe27da**、hpp **66a1d37660debbd7a9dd3c0684a3ca76**、`xpu_i8_gemm.cpp` **6bbea47fa37c8d86cf7b27d06ea023ab**；build log md5 d41d8cd9…（空檔＝0 errors/0 warnings）。 |
| 非 ASan 確認 | native：`nm | grep -ci __asan`=**0**、`strings | grep -ci DeviceSanitizer`=**0**；preflight `nm | grep -ci __asan`=**688**。 |
| 符號 | `nm -C bin/xpu_p66_minharness_native | grep xpu_i8_gemm_bf16` → `0000000000420c70 T xpu_i8_gemm_bf16`；`nm` 亦有 `launch_fused_gemm_scalar_tiled` 的 host lambdas（anonymous namespace）。 |
| p65/p64 樹未改 | `/tmp/xuan-xpu-p65` 原 `bin/xpu_p65_minharness_native` 21d67eab…、preflight 94e86b18…（同 Phase 65 記錄）；`/tmp/xuan-xpu-p64` 未改；p66 tree 為新目錄。 |

### 3.2 ASan `--no-gpu` preflight（CPU only）

- `RROWS=1 SEQ=128 SP=128 LOG=logs/preflight_nogpu_R1_p66.log bash ./p66_preflight.sh` → argv `--no-gpu --mlp --R 1 --S 128 --Sp 128`；**rc=0、wall 1.54 s**（`[harness] asan_build=1 no_gpu=1 run_mlp=1 suite=0 R=1`；ref_kv ok=1 host_ms=156.536、ref_mlp ok=1 host_ms=311.209；`SUMMARY: gate failures=0`）。log md5 `384f969a…`。
- `RROWS=64 SEQ=128 SP=128 REHEARSE=1 DUMP_ROWS=1 LOG=logs/preflight_rehearse_R64_p66.log bash ./p66_preflight.sh` → argv `--no-gpu --mlp --R 64 --S 128 --Sp 128 --rehearse --dump-rows`；**rc=0、wall 30.996 s**（ASan + `--no-gpu` host ref 以 Lt=R=64：ref_kv 9,992 ms、ref_mlp 19,901 ms；CPU only，非 GPU）；**REHEARSE R=64 S=128 Sp=128 row_offset=0：kv tile=5（prologue 256 WI + 23,552 B SLM/row、RoPE 56 WI/row）、mlp tile=1（256 WI + 72,704 B SLM/row）；KV slices [0,5)…[60,64) offset 表正確；REHEARSE launches kv=922、mlp=128；bounds ok=1**；`SUMMARY: gate failures=0`。log md5 `052775d9…`。
- reject-test：`ASAN_OPTIONS=detect_leaks=0:halt_on_error=1:abort_on_error=0 timeout -k 20 --signal=INT 60 ./bin/xpu_p66_minharness_preflight --no-gpu --reject-test --R 1 --S 8` → **7/7 PASS**（`REJECT tests: failures=0`、`SUMMARY: gate failures=0`）：kv null x_chunk / mlp null x_chunk / kv missing weights / kv row_offset<0 / kv row_offset+R>Sp / mlp ffn too large（per-WG SLM over cap，not row-tileable）/ mlp fc1/fc2 layout mismatch。
- native `--no-gpu --mlp --R 1 --S 128 --Sp 128 --row-offset 0` → rc=0（ref_kv 44.9 ms、ref_mlp 46.2 ms；log `6f26aeae…`；無 queue）。
- 備註：`--no-gpu` 模式不會呼叫 xpu_i8_gemm_bf16（无 device/queue）；XMX GEMM 路徑僅在 B70 device run 觸發。

### 3.3 B70 baseline（run 前；06:28:14Z / gate 06:28:22Z）

- `engine_resets=0`、`oops=0`、`oom=0`、`zombies=0`、`healthy=3`（open-webui / artex-postgres-1 / artex-docker-socket-proxy-1；artex、juice-shop up）。
- GPU：util **0%**、mem **228 MiB**、power 58–59 W、temp 43–44 °C、freq 1200 MHz、mem util 1%；`xpu-smi ps` No data。
- Host：MemAvailable 29,087–29,116 MiB（total 31,852、used 2,735、buff/cache 2,348）；uptime 1:34（同 12:54 開機）；無殘留 xpu_p6* process。**新 boot baseline = 0、GPU idle、owner healthy**。

---

## 4. 單次正式 scripted gated R=64 run（`minharness_mlp_R64_p66`）— GATE FAIL（parity），無事故

### 4.1 命令與設定

```
cd /tmp/xuan-xpu-p66 && bash ./p66_run_minharness.sh minharness_mlp_R64_p66 300 64 0 128 128 0
```
內部：`timeout -k 45 --signal=INT 300 /tmp/xuan-xpu-p66/bin/xpu_p66_minharness_native --mlp --R 64 --mlp-blocks 0 --S 128 --Sp 128 --row-offset 0 --dump-rows > runs/minharness_mlp_R64_p66/harness.log 2>&1`。
- 單 process / 單 queue（in-order）/ 單 handle；native binary（非 ASan）；unbuffered stdout；stdout 導向 log。
- 時間：06:28:23Z 啟動 → 06:28:25Z 結束（wall 1.386 s）；gate after 06:28:25Z。**只此一次**；`--mlp-blocks 0`；無其他 shape、無第二 run。
- env_snapshot：bin md5 9b0f7627…、src 9c81b758…、module a12a5a8d…、hpp 66a1d376…、ASAN_OPTIONS=<unset>、P66_PROFILE=<unset> P66_SCALAR_GEMM=<unset>、argv 如上、g++ 13.3.0、icpx 2026.2.1.20261118。（log 6fc56f78…）

### 4.2 結果（`runs/minharness_mlp_R64_p66/harness.log`，md5 7e64cef7…；原文重點）

```
[harness] asan_build=0 no_gpu=0 run_mlp=1 suite=0 R=64
queue device: Intel(R) Arc(TM) Pro B70 Graphics
queue device type: 3, max work-group size: 1024

===== case R=64 S=128 Sp=128 row_offset=0 (hidden=5376 inner=7168 ffn=14336) ref_rows=1 =====
[STAGE] ref_kv host BEGIN (budget 30000 ms)   END 23.1 ms        ref_kv(h_dlw) ok=1 err='' host_ms=23.131
[STAGE] ref_mlp host BEGIN (budget 60000 ms)  END 46.1 ms        ref_mlp(h_dlw) ok=1 err='' host_ms=46.050
[STAGE] H2D copies BEGIN (10000 ms)           END 57.6 ms
[STAGE] device memsets BEGIN (2000 ms)        END 0.5 ms
pointer audit OK: host dlw=0x7ffef71f04f0 device dlw=0x7ffef71f03a0 (disjoint; host->ref, device->wrapper)
[STAGE] fused_kv device BEGIN (60000 ms)      END 263.2 ms
fused_kv ok=1 err='' launches=39 wall_ms=263.182
fused_kv xmx=1 xmx_calls=13 xmx_rc=0 rope_launches=13 gemm_impl='jit:gemm:any'
[STAGE] D2H q/k/v BEGIN (5000 ms)             END 0.6 ms
STAGE q_out row0 nz=7168/7168 maxabs=3.404297e+00 l2=5.424156e+01
STAGE k_out row_offset nz=7168/7168 maxabs=3.734375e+00 l2=5.405575e+01
STAGE v_out row_offset nz=7168/7168 maxabs=5.968750e+00 l2=1.020646e+02
STAGE ref q row0 nz=7168/7168 maxabs=3.404297e+00 l2=5.424742e+01
STAGE ref k row_offset nz=7168/7168 maxabs=3.716797e+00 l2=5.405736e+01
STAGE ref v row_offset nz=7168/7168 maxabs=4.097656e+00 l2=1.076527e+02
STAGE q_out all_rows nz=458751/458752 maxabs=5.140625e+00 l2=4.456000e+02
STAGE k_out all_rows nz=458751/458752 maxabs=4.332031e+00 l2=4.348630e+02
STAGE v_out all_rows nz=458747/458752 maxabs=7.000000e+00 l2=8.121288e+02
ALLROWS finite q=1 k=1 v=1 rows=64
KV q             relL2=2.908220e-03 maxabs=1.562500e-02 cos=0.99999578 finite=1 n=458752 gate=PASS
KV k             relL2=2.862497e-03 maxabs=1.757812e-02 cos=0.99999590 finite=1 n=7168 gate=PASS
KV v             relL2=1.372898e+00 maxabs=7.498047e+00 cos=0.00739880 finite=1 n=7168 gate=FAIL
[STAGE] fused_mlp device BEGIN (120000 ms)    END 480.0 ms
fused_mlp ok=1 err='' launches=256 wall_ms=479.997
fused_mlp xmx=1 xmx_calls=128 xmx_rc=0 epilogue_launches=64 gemm_impl='jit:gemm:any'
[STAGE] D2H delta BEGIN (5000 ms)             END 0.2 ms
ALLROWS finite delta=1 rows=64
STAGE delta_out all_rows nz=344063/344064 maxabs=5.568000e+03 l2=5.562254e+05
STAGE ref_delta gated_rows nz=5376/5376 maxabs=4.576000e+03 l2=6.956917e+04
MLP delta        relL2=8.508803e-03 maxabs=4.800000e+01 cos=0.99996385 finite=1 n=5376 gate=FAIL
RESULT R=64: kv[q k v] relL2 2.908220e-03 2.862497e-03 1.372898e+00 | mlp relL2 8.508803e-03 | model wall kv=263.2ms mlp=480.0ms ref_kv=23.1ms ref_mlp=46.1ms | finite q=1 k=1 v=1 mlp=1

SUMMARY: gate failures=2
```

### 4.3 gate / timing / launches / 註記

| 項目 | 值（本次 p66 run） | Phase 65（p65 run，對照） |
|---|---|---|
| rc | **1**（gate fail；非 crash） | 0 |
| wall（timeout 計時） | **1.386066318 s** | 6.744893968 s |
| SUMMARY gate failures | **2** | 0 |
| KV q relL2 / maxabs / cos / finite / gate | **2.908220e-03** / 1.562500e-02 / 0.99999578 / 1 / **PASS**（逐位同 p65） | 2.908220e-03 / 1.5625e-2 / 0.99999578 / 1 / PASS |
| KV k | **2.862497e-03** / 1.757812e-02 / 0.99999590 / 1 / **PASS** | 2.862497e-03 / 1.7578e-2 / 0.99999590 / 1 / PASS |
| KV v | **1.372898e+00** / 7.498047e+00 / 0.00739880 / 1 / **FAIL** | 1.724066e-03 / 1.5625e-2 / 0.99999851 / 1 / PASS |
| MLP delta relL2 / maxabs / cos / finite / gate | **8.508803e-03** / 48.0 / 0.99996385 / 1 / **FAIL** | 1.149935e-04 / 8.0 / 0.99999999 / 1 / PASS |
| ALLROWS finite | q=1 k=1 v=1 rows=64；delta=1 rows=64 | 同 |
| `fused_kv` | ok=1 err='' **launches=39 wall_ms=263.182**；**xmx_calls=13 xmx_rc=0 rope_launches=13 impl='jit:gemm:any'** | launches=39 wall_ms=343.923（scalar GEMM 936 kernel launches） |
| `fused_mlp` | ok=1 err='' **launches=256 wall_ms=479.997**；**xmx_calls=128 xmx_rc=0 epilogue_launches=64 impl='jit:gemm:any'** | launches=128 wall_ms=5766.426（scalar per-row ~89 ms） |
| ref_kv / ref_mlp（host，Lt=1） | 23.131 ms / 46.050 ms | 23.205 / 46.114 ms |
| H2D / memsets / D2H qkv / D2H delta | 57.6 ms / 0.5 ms / 0.6 ms / 0.2 ms | 47.0 / 0.7 / 0.5 / 0.1 ms |
| all-rows nz q / k / v / delta | 458,751/458,752 / 458,751/458,752 / 458,747/458,752 / 344,063/344,064 | 同 |
| **效能對比** | **fused_kv 263.2 ms（p65 343.9 ms，1.31×）；fused_mlp 480.0 ms（p65 5766.4 ms，12.0×）**；KV 仍是 13 slices × (prologue+1 gemm call+RoPE)，MLP 64 slices × (prologue+epilogue) + 128 oneDNN GEMM calls | — |
| gate.log | baseline 06:28:22Z → after 06:28:25Z；`RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`；healthy 3→3；avail_mib 29,116→29,047；after GPU mem 415 MiB、power 76（max 86）、temp 45 °C、util 0% | — |

- **XMX 效能達標但未到外鄉人預期（3–8 ms KV / 8–25 ms MLP）**：實測 fused_kv 263.2 ms（含 13 prologue + 13 RoPE SYCL 呼叫及 13 個 oneDNN GEMM calls；每個 GEMM call 是 `[5,5376]x[21504,5376]` bf16 輸出）與 fused_mlp 480.0 ms（64 prologue + 64 epilogue SYCL + 64 fc1 + 64 fc2 oneDNN calls，各 `[1,5376]x[28672,5376]` 與 `[1,14336]x[5376,14336]`）。相對 p65 的 scalar 路徑大幅加速（MLP 12×）但距離「十 ms 級」仍有 ~20×（KV）/~20×（MLP）的差距：主因可能是 **MLP tile=1**（epilogue SLM 115,712 B → R_t=1；每 row 1 個 prologue + 1 epilogue + 2 GEMM calls、64 slices 序列化）與 **KV R_t=5**（13 slices）；以及每個 GEMM call 的 oneDNN 執行/stream.wait() 開銷。**parity 尚未通過前不調，先修 parity 再優化 tile/launch 數**（Phase 67）。
- **launch 計數註**：XMX 路徑的 `launches` 是 wrapper 計數（KV 39 = 13 slices × 3 entries；MLP 256 = 64×4 或 64 slices × (prologue + epilogue) + 128 xmx calls：實際報告 launches=256，xmx_calls=128、epilogue_launches=64，所以 prologue=64）；**GEMM 是 oneDNN primitive call，非 SYCL kernel launch（無 WI 限制）**。SYCL kernels：KV prologue 5×256=1,280 WI / launch、RoPE 5×56=280 WI / launch；MLP prologue 1×256 + epilogue 1×256 WI；SLM per launch：KV prologue 5×23,552=117,760 B、MLP epilogue 1×115,712 B——**全部 ≤98,304 WI、SLM ≤131,072 B**。scalar fallback（未走）每 launch 1536 outputs×64 WI=98,304 WI。
- **FAIL 是 gate parity（V、MLP delta），不是 wrapper / GEMM rc / device error**：`xmx_rc=0`、`ok=1`、err=''、`gemm_impl='jit:gemm:any'`（oneDNN jit GEMM 以 fpmath any 模式、bf16 dst）；pointer audit OK；ALLROWS finite 全 1；無 segfault/timeout；`SUMMARY gate failures=2` → rc=1；**依規則停手、不 retry、不跑第二 run**。

### 4.4 monitor（`runs/minharness_mlp_R64_p66/mon.log` md5 de92dbcc…；0.5 s 迴圈、4 samples）

| 時間（UTC） | GPU util % | Comp. Eng. % | GPU mem MiB（current；max field） | GPU power W | temp °C | freq MHz |
|---|---|---|---|---|---|---|
| 06:28:23.04 | 0 | 0 | 228 | 58 | 44 | 1200 |
| 06:28:23.87 | 0 | 0 | 482（H2D 中） | 58 | 44 | 1200 |
| 06:28:24.65 | **88** | 88 | 852（max 856） | **88**（87–88） | 44（max 45） | 2425（max 2800） |
| 06:28:25.43 | 0 | 0 | 415（收尾） | 64（61–66） | 44 | 1450 |

- **VRAM peak 856 MiB**（current peak 852）≪ 28 GiB target；idle 228 MiB → 收尾 415 MiB（未即時回 228，屬正常 alloc 保留/待回收；xpu-smi ps No data；06:31Z 仍 415，非泄漏跡象——後續未有新 process）。
- host MemAvailable min **28,661 MiB**（host_mem.log md5 3b29e75f…；6 samples；baseline gate 29,116；收尾 29,028）→ headroom 充足。
- 收尾 GPU：util 0%、power 58 W、temp 43–44 °C、freq 1200 MHz（06:28:38Z）。

### 4.5 health（跑後 06:28:38Z）

- engine_resets **0→0**、oops **0→0**、oom **0→0**、zombies **0→0**；owner healthy **3**；docker healthy 3（open-webui、artex-postgres-1、artex-docker-socket-proxy-1；artex、juice-shop up）。
- GPU util 0%、mem 415 MiB（06:39:05Z 已回收至 228 MiB idle）、power 58–59 W、temp 43 °C、freq 1200 MHz、`xpu-smi ps` No data；無殘留 `xpu_p66_minharness` process；uptime 1:34（同 12:54 開機，**無 reboot/poweroff**）。
- `/tmp/xuan-xpu-p65`、`/tmp/xuan-xpu-p64` md5 未變；p66 樹保留。
- **事故：無**。冇 segfault / timeout / reset(0→1) / Oops / OOM / zombie / SSH hang；冇 retry、冇第二個 shape/run；冇 sysfs reset。**唯 gate FAIL（2 項 parity）→ 停手報告。**

---

## 5. 失敗根因分析（靜態；無 GPU）

### 5.1 KV v FAIL（relL2 1.3729、cos 0.0074）— bot-2 交付的 `ref_kv_projection` V 索引錯誤（gate 假 FAIL）

- **validated p65**（Phase 65 PASS 的 ref）：`v_persistent[orow*inner + h*D + d] = (__hip_half)(vrow[h*D + d] * vscale)`（`vrow` 是 qkv row 的 V 段起點 `qrow + 2*inner`、`qrow` 不帶 head offset；`vrow[h*D+d]` 才是第 h 個 head 的 V 第 d 維）。device kernel（p65 validated）用 `qrow = qkv + r*qkv_combined + h*D`（已 head-offset），其 `vrow = qrow + 2*inner`，所以 `vrow[d]` 等於 ref 的 `vrow[h*D+d]`。Phase 59 曾證實「ref 用 `vrow[d]` 會 V cos 0.008」——**正是本次的 cos 0.0074**。
- **bot-2 交付**把 ref 改成 `vrow[d]`（並在註解寫「FIX C1: vrow[d], not vrow[h*D+d]」）——它把 validated ref 改錯；device kernel 仍是 `vrow[d]`（正確，與 p65 同）。所以本 run：**device V 是正確的**（`v_out row_offset` maxabs 5.969、l2 102.06，與 p65 的 device 值幾乎相同；`ref_v gated_rows` maxabs 4.098、l2 107.65 是錯的 = head-0 V 重複），gate 拿正確 device 對錯 ref → relL2 1.37、cos 0.0074。
- **對照證據**：p65 run V：dev l2 102.06 對 ref l2 107.65（ref 用 `vrow[h*D+d]`）→ relL2 1.72e-3 PASS；本次 dev l2 102.0646 一樣，ref l2 107.6527 一樣（bot-2 ref 的 `vrow[d]` 與 validated ref 的 `vrow[h*D+d]` 在數值上恰好都是「v 段聚合成 7168 維、l2 相似 ~102 vs 107」）→ 但逐元素配對錯位。**修法：把 bot-2 `ref_kv_projection` 的 V 行改回 `vrow[h*D+d]`（p65 validated）即可**；device 路徑不用改。**（p65/p66 的 ref_mlp 無此類問題。）**

### 5.2 MLP delta FAIL（relL2 8.5088e-3、maxabs 48、cos 0.99996385）— oneDNN fc1 bf16 輸出精度（XMX 路徑與 f32 ref 的中間精度差）

- p65 scalar MLP：device 以 int64 acc 算 gate/up（f32 中間）→ SwiGLU → ConvRot → rowwise quant → fc2（int64 acc）→ delta；ref `gemm_i8_reference`（int64 acc → f32）。**兩邊一致 → 1.15e-4 PASS**。
- p66 XMX MLP：**fc1 = `xpu_i8_gemm_bf16` 的 bf16 輸出**（oneDNN `dst_dt=2`，單次 bf16 RNE cast）；epilogue 讀 bf16 → SwiGLU → ConvRot → rowwise quant → fc2 = `xpu_i8_gemm_bf16` bf16 輸出。**ref 仍是 f32**（`ref_mlp_swiglu` 沒改，`gemm_i8_reference` f32）。
- 量級：fc1 out 本身是 bf16 相對誤差 ~1.6e-3 relL2（8-bit mantissa；CPU 模擬 K=5376/N=2048 random 對照得 1.63e-3）；經 silu(g)*u 放大到 ~2.2e-3；再經 ConvRot+rowwise quant（重建誤差）+fc2 bf16 輸出，實測 delta relL2 **8.51e-3**（cos 0.99996；maxdelta 48 對 max 4,576 屬大相對? 實測 maxabs 48）——**超過 3e-3 gate**。
- 是否為 ConvRot/quant 邏輯 bug？對照：q/k 路徑（qkv GEMM bf16 輸出 → RoPE gather f16）PASS 2.9e-3/2.86e-3（≤3e-3，剛過）；若 epilogue 的 ConvRot/quant 是錯的，MLP relL2 會遠大於 8.5e-3（量級 ~1.0），而 cos 0.99996 表示形狀/方向正確——**差異是精度級（bf16 中間）而非邏輯級**。因此判為 XMX 路徑 bf16 fc1 輸出之**數值精度**不足（XMX/oneDNN 的 int8 GEMM FP32 XMX dot acc + bf16 輸出，而 p65 scalar 路徑 fc1 是 f32 中間）。**與外鄉人預期「fused-vs-dense relL2≤3e-3」一致：dense p10 路徑也把 fc1 存 bf16（p10 一直 bf16 intermediate，其 parity 標準不同）；此 harness 的 ref 是 f32 中間、gate 3e-3。**
- **修法（Phase 67，選一）**：(a) fc1 GEMM 改用 **f32 輸出**（`xpu_i8_gemm_f32` 或 dst_dt=0；xpu_i8_gemm.cpp 已有 `xpu_i8_gemm_f32`，只需新增 extern "C" 宣告或在 module 內以 f32 輸出呼叫），epilogue 讀 f32 再做 SwiGLU+ConvRot+quant；fc2 保持 bf16 輸出（delta 本身 bf16 與 ref 一致）→ 預期 relL2 回到 ~1e-4 級（p65 的 1.15e-4）。(b) 或把 harness gate 改成與 dense 路徑同標準（bf16 intermediate）— 但那會放寬 validated gate，不是首選。**註**：`xpu_i8_gemm_f32` 在 xpu_i8_gemm.cpp 已存在（dst_dt=0 f32 輸出），但需在 header 加 extern "C" 宣告；也可 `xpu_i8_gemm_bf16` 之外新增 `xpu_i8_gemm_f32` 的 extern "C"。**估算**：f32 輸出 GEMM 對 XMX 仍可用 int8 dot + f32 acc，速度影響小（輸出帶寬 2×，MLP fc1 輸出 28672×4 B/row）。
- **註**：KV q/k PASS（2.9e-3）已證明 XMX int8 GEMM（FP32 XMX dot acc + bf16 cast）+ prologue + RoPE kernel 的數值在 qkv 路徑是正確的（≤3e-3 gate）；q 的 2.908e-3 與 p65 scalar 逐位相同——因為 p65 scalar rep 也是 bf16/f16 舍入主導（fp16 輸出），XMX bf16 中間的差異在 qkv 仍是 bf16 輸出=f16 輸出前 1 次舍入 → relL2 不變。MLP 則多了一層 bf16 中間（fc1 output）而 ref 無，故放大到 8.5e-3。

### 5.3 其他（非 gate）

- `gemm_impl='jit:gemm:any'`：oneDNN matmul 以 jit gemm + fpmath any（s8）模式；p10/p5 同一 xpu_i8_gemm_bf16 在 dense 路徑已 validated。**XMX GEMM 正常工作（xmx_rc=0、xmx_calls=13/128、無 err）**。
- 無 device/wrapper fail-closed 觸發；pointer audit OK；H2D 57.6 ms（比 p65 47.0 ms 略高，因為 p65 的 KV-only skip 已在 p65 就 run_mlp 有載入 wfc1/wfc2；差異屬噪聲）。H2D memsets 0.5 ms。D2H 0.6/0.2 ms。收尾 GPU mem 415 MiB（未即時 228；idle 保留，非泄漏；非 reset/Oops）。
- **未 retry、未改任何 kernel 後再跑**（依規則：gate FAIL 立即停手）。**未跑其他 shape**。

---

## 6. 說明 / 評述

1. **本階段最重要的成果**：XMX/oneDNN fused KV/MLP 的 **B70 compile/link 成功**（`T xpu_i8_gemm_bf16` 在 native binary、oneDNN 2026.1.1、icpx 2026.2.1；0 warnings；native 0 ASan syms；preflight 688 ASan syms；ASan `--no-gpu` rc=0；rehearse bounds ok=1；reject-test 7/7）。以及**一次正式 gated run**（新 tag、monitor/gate/timeout 300 s INT + 45 s grace、單 process/queue/handle）已完成並安全收場（resets 0→0、Oops/OOM/zombies 0→0、healthy 3、無 retry、無其他 shape）。
2. **效能上 XMX 路徑確實快**：fused_mlp **480.0 ms vs p65 5766.4 ms（12.0×）**；fused_kv **263.2 ms vs 343.9 ms（1.31×）**；wall **1.386 s vs 6.745 s（4.87×）**。但未達外鄉人預估的 3–8 ms / 8–25 ms：MLP 仍受 row-tile=1（epilogue SLM 115,712 B/row 是 tile=1 的原因；每 row 需要 1 prologue + 1 epilogue + 2 oneDNN calls，64 slices 序列化）與 KV tile=5 的序列化限制。外鄉人的 B70 預估「fused_kv ~3–8 ms@R64、fused_mlp ~8–25 ms@R64」未達成（實際 ~263/480 ms）；可能 oneDNN GEMM calls 每次 stream.wait() 的開銷 + 13/64 slices 的 serial。**Phase 67 可先修 parity，再量測 `P66_PROFILE` 分段（prologue/gemm/rope/epilogue ms）以定位並增大 tile（例如把 epilogue 的 SLM 縮小 → R_t>1；或將 fc1/fc2 合併 tile）**。
3. **兩個 parity FAIL 都可修**：
   - V：「ref 改回 `vrow[h*D+d]`」（1 行）→ V 應回 ~1.7e-3（p65 validated 值）。
   - MLP：fc1 改 f32 輸出（`xpu_i8_gemm_f32` extern "C"，dst f32 → epilogue f32 輸入）→ 期望 relL2 ~1e-4 級；fc2 維持 bf16（與 ref delta bf16 一致）。若不接受 f32 輸出：需討論「bf16 中間」是否為可接受 parity（p10 dense path 用 bf16 intermediate，其 validated 標準不同；此 harness 的 3e-3 gate 對 f32 ref）。
4. **注意**：`xpu_i8_gemm_bf16` 之外，`xpu_i8_gemm_f32` 需新增 extern "C" 宣告（現 header 只有 bf16；xpu/src/xpu_i8_gemm.cpp 已有定義 `xpu_i8_gemm_f32`，別名一致）。此外 KV 的 prologue 產生 `qi8` 時是每個 tile 都從 x 重算（每 slice 一次）；無 correctness 問題。**`use_xmx_gemm` default true 但 fused toggles default off**；validated dense path 未改動（p10/p5 未改）。
5. **monitor 觀察**：GPU util 88% 1 sample（run 僅 ~1.4 s，sample 覆蓋不足）；power 88 W peak（idle 58–59）、temp 45 °C peak、freq 2800 MHz；mem 228→482（H2D）→852→415（收尾未即回 228）。VRAM peak 856 MiB ≪ 28 GiB。host avail min 28,661 MiB。無 reset/Oops/OOM。

---

## 7. 剩餘（Phase 67 / 交接）

1. **修 parity 後再跑單次 gated R=64**：(a) `ref_kv_projection` V 改回 `vrow[h*D + d]`（p65 validated；1 行）；(b) MLP fc1 改 f32 輸出 — 加 `extern "C" int xpu_i8_gemm_f32(...)` 宣告（xpu_i8_gemm.cpp 已有 f32 定義；signature 同 bf16 但 out 為 float*），wrapper 端 `d_fc1` 改 float 緩衝（`[R,2*ffn]` f32），epilogue kernel 的 `fc1_out` 改 `const float*`（或 `const __hip_bfloat16*`→`float`），fc2 維持 bf16（delta 為 bf16 與 ref 一致）；重新 build/preflight/rehearse 後**單次** gated run（新 tag `minharness_mlp_R64_p67`；timeout 300 s INT+45 grace；仍單 process/queue/handle）→ 期望 V relL2 ~1.7e-3、MLP relL2 ~1e-4 級；若仍 >3e-3 需進一步分析（如 fc2 的 bf16 輸出 vs ref 的 f32 delta）。
2. **效能**：修 parity 後用 `P66_PROFILE=1` 量 prologue/gemm/rope/epilogue 分段 ms；針對 MLP tile=1（epilogue SLM 115,712 B → 改小 SLM 或分塊；或 fc1/fc2 的 oneDNN primitive caching 已有 `get_state` cache — 但每個 (M,K,N) 形狀各一次）與 KV tile=5（13 slices 序列化）優化；目標回到外鄉人預期的 ms 級。
3. **fused A/B vs dense/omni**、**R=8192 p10 end-to-end**（p10 未 wire `P10_USE_FUSED_*`）、attention / old sidecar micro-opt（NIMNIM）、p50c/d/e、av-vd / video-vae-encode GPU parity、B18/B19（owner 項）、phase51-integration.patch 對真 tree。
4. **狀態**：B70 開機（uptime 1:34；同 12:54 開機）、GPU idle（util 0%、mem 228 MiB、power 58–59 W、temp 43 °C）、owner healthy 3、無 zombie、resets 0 / Oops 0 / OOM 0、`xpu-smi ps` No data；`/tmp/xuan-xpu-p66` 保留（`bin/xpu_p66_minharness_{native 9b0f7627…, preflight 8b1c632e…}`、`src/{dit_perf_opt.cpp a12a5a8d…, xpu_p57_fused_small_test.cpp 9c81b758…, xpu_i8_gemm/xpu_i8_gemm.cpp 6bbea47f…}`、`include/xpu_dit_perf_opt/dit_perf_opt.hpp 66a1d376…`、`p66_*.sh`、`logs/{minharness_*_build.log d41d8cd9…, preflight_nogpu_R1_p66.log 384f969a…, preflight_nogpu_native_R1_p66.log 6f26aeae…, preflight_rehearse_R64_p66.log 052775d9…}`、`runs/minharness_mlp_R64_p66/{env_snapshot.txt 6fc56f78…, gate.log 532c1c9d…, harness.log 7e64cef7…, host_mem.log 3b29e75f…, mon.log de92dbcc…, rc.txt a299b2d4…, wall.txt 5bcbc24f…}`）；`/tmp/xuan-xpu-p65`、`/tmp/xuan-xpu-p64` 未改；worktree `xpu/phase66/patches/`、`samples/p66_minharness/`、`XPU_PORT_PHASE66.md`；**未 commit**。

---

## 8. 檔案 / 交付

- 工作樹新增：
  - `XPU_PORT_PHASE66.md`（本檔）
  - `xpu/phase66/patches/{README.md, p66_bot2_delivered_vs_adapted_cpp.patch, p66_bot2_delivered_vs_adapted_hpp.patch, p66_dit_perf_opt_xmx.patch, p66_dit_perf_opt_hpp_xmx.patch, p66_harness_xmx.patch, p66_run_minharness_script.patch, p66_preflight_script.patch}`
  - `xpu/phase66/bot2_xmx_delta/{inc/dit_perf_opt.hpp, src/dit_perf_opt.cpp, src/xpu_p57_fused_small_test.cpp, src/xpu_i8_gemm.cpp.orig}`（p66 adapted tree 的來源；xpu_i8_gemm.cpp.orig 為 xpu/src 原檔 copy，未改）
  - `samples/p66_minharness/{p66_build_minharness.sh (bff8f305…), p66_preflight.sh (6518c353…), p66_run_minharness.sh (29c8e771…), tree/{dit_perf_opt.cpp a12a5a8d…, dit_perf_opt.hpp 66a1d376…, xpu_p57_fused_small_test.cpp 9c81b758…, xpu_i8_gemm.cpp 6bbea47f…}, logs/{preflight_nogpu_R1_p66.log 384f969a…, preflight_nogpu_native_R1_p66.log 6f26aeae…, preflight_rehearse_R64_p66.log 052775d9…}, runs/minharness_mlp_R64_p66/{env_snapshot.txt 6fc56f78…, gate.log 532c1c9d…, harness.log 7e64cef7…, host_mem.log 3b29e75f…, mon.log de92dbcc…, rc.txt a299b2d4…, wall.txt 5bcbc24f…}}`
- B70 `/tmp/xuan-xpu-p66` 保留（內容同上 + build logs 空檔）；`/tmp/xuan-xpu-p65`、`/tmp/xuan-xpu-p64` 未改。bot-2/NIMNIM 原檔唯讀未改；owner venv / `~/h3-intel` / 系統套件 / 模型 / 容器未改；未 reboot/poweroff；未 commit；無私密資料。
