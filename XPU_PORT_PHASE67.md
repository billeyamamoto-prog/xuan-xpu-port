# XPU 第六十七階段：修 Phase 66 兩個 parity items（ref V index、fc1 f32 output）→ 單次 gated native R=64 run（新 tag `minharness_mlp_R64_p67`）— **GATE PASS（gate failures=0）**，無事故

日期：2026-12-25（CST 14:42–14:52；UTC 06:42–06:52）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p67`（**保留**；由 `/tmp/xuan-xpu-p66` `cp -a` 完整 copy；p66/p65/p64/p63/p62 原樹未改）· bot-2 / NIMNIM 原檔未改（唯讀）· 未改 owner venv／`~/h3-intel`／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit。

環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1（`icpx 2026.2.1.20261118`）、oneDNN 2026.1.1（`-I /opt/intel/oneapi/dnnl/2026.1/include -L .../lib -ldnnl -Wl,-rpath,...`）、g++ 13.3.0、uptime 1:54（同一個 12:54 +08 開機）。**baseline（06:48:26Z）engine_resets=0、Oops=0、OOM=0、zombies=0、owner healthy=3、GPU idle 228 MiB / util 0% / power 58 W / temp 44 °C；host avail 29,025 MiB。**

> **本階段結論（一句）**：兩個 parity item 都修好——(a) host ref `ref_kv_projection` 的 V index 還原 p65 validated `vrow[h*D+d]`（device V 不動）；(b) MLP fc1 GEMM 改用 **f32 output** 的 oneDNN/XMX int8 GEMM **`xpu_i8_gemm_f32`**（dst f32，根本冇中間 bf16 cast），epilogue 讀 f32（`launch_fused_mlp_epilogue_tile_f32in`），fc2 維持 `xpu_i8_gemm_bf16`（fc1 f32 output 只需 header 加 `extern "C" xpu_i8_gemm_f32` 宣告 + wrapper 用 f32 緩衝 + epilogue template，`xpu_i8_gemm.cpp` 本身一行都冇改）；icpx 2026.2.1 + dnnl 2026.1 **compile/link rc=0、0 errors/0 warnings**（native **b62221b6…**、preflight **edc76484…**；native 0 ASan syms、preflight 688；`T xpu_i8_gemm_bf16` + `T xpu_i8_gemm_f32` 都存在）；ASan `--no-gpu` preflight rc=0（1.51 s）、rehearse R=64 rc=0（bounds ok=1、kv tile=5 / mlp tile=1）、reject-test 7/7 PASS；**只跑了一次**正式 scripted gated native R=64 run **`minharness_mlp_R64_p67`**（timeout INT 300 s + 45 s grace，單 process/queue/handle、unbuffered）：**rc=0、wall 1.316 s、`GATE: PASS`、`SUMMARY: gate failures=0`**——**KV q/k/v 全 PASS**（2.908220e-03 / 2.862497e-03 / **1.724066e-03**，cos 0.99999578 / 0.99999590 / 0.99999851，maxabs 1.5625e-2 / 1.7578e-2 / 1.5625e-2）、**MLP delta PASS 1.149935e-04**（cos 0.99999999、maxabs 8.0）——**p65 validated 的值逐位相同**（V 1.724066e-03、MLP 1.149935e-04）；fused_kv 232.942 ms（xmx_calls=13、xmx_rc=0、rope_launches=13、gemm_impl=`jit:gemm:any`）、fused_mlp 482.482 ms（xmx_calls=128、xmx_rc=0、epilogue_launches=64）；**無 segfault/timeout/reset(0→0)/Oops/OOM/zombie**；GPU util 峰值 100%、VRAM peak **859 MiB**、power peak 97 W、temp 45 °C、host avail min **28,626 MiB**、healthy 3→3；**無 retry、無第二個 shape/run**。**fused MLP 是否為 linear-time、tile 優化、fused A/B vs dense/omni 等仍待 Phase 68。**

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 236）** | 從 `/tmp/xuan-xpu-p66` copy 到 `/tmp/xuan-xpu-p67`（`cp -a`；p66/p65/p64 原樹未改），只修兩個 parity items： (a) host reference V index；(b) fc1 GEMM f32 output；保持 toggles default off / validated dense path 不變；rebuild native+ASan；ASan `--no-gpu` preflight rc=0（≤60 s）；rehearse R=64/reject-test；然後**一次** gated native R=64 run（新 tag `minharness_mlp_R64_p67`，timeout INT 300 s + 45 s grace、單 process/queue/handle、VRAM<28 GiB、monitor/gate 完整）；更新 `XPU_PORT_PHASE67.md`、`xpu/phase67/patches/`、`samples/p67_minharness/`；不 commit。 |
| **(a) ref V index 修復（1 行）** | `dit_perf_opt.cpp` `ref_kv_projection`（host ref）：`v_persistent[orow*inner + h*D + d] = (__hip_half)(vrow[d] * vscale);` → **`vrow[h*D+d] * vscale`**（p65 validated ref：`vrow` 係 qkv row 的 V 段起點 `qrow + 2*inner`，冇 head offset，所以要 `h*D+d`）。**device kernel 3 `launch_qk_rmsnorm_rope_gather_tile` 的 V 行 `vrow[d]`（`qrow` 已 `+h*D`）完全不動**。p67 diff 見 `xpu/phase67/patches/p67_dit_perf_opt_fix.patch` hunk @@ -632。 |
| **(b) fc1 f32 output（`xpu_i8_gemm_f32`）** | `xpu_i8_gemm.cpp`（md5 6bbea47f…，未改）**本來已有** `int xpu_i8_gemm_f32(a_i8,w_i8,a_scale,w_scale,w_scale_scalar,bias,out_f32,M,K,N,q,impl_out)`（`run_gemm(..., dst_dt=0)` → `DT::f32` dst；same oneDNN matmul + `set_scales(SRC,(1<<0)|(1<<1),{1,K})` + `set_scales(WEIGHTS,(1<<1))` + `fpmath_mode::any`；`impl_out` 同 `jit:gemm:any`）。p67 只加：**header `extern "C" int xpu_i8_gemm_f32(...)` 宣告**（namespace `xpu_dit_perf_opt` 內 C linkage；符號 `xpu_i8_gemm_f32`，定義喺 xpu_i8_gemm.cpp）；**`DitPerfOptConfig::f32_fc1_output = true`** 新 toggle；MLP wrapper 在 `cfg.use_xmx_gemm && cfg.f32_fc1_output` 時 `d_fc1_f32 = malloc_device<float>(R*2*ffn)`、fc1 呼叫 `xpu_i8_gemm_f32(..., d_fc1_f32, rows, hidden, 2*ffn, &q, &impl)`（rc!=0 → fail-closed `mlp: xpu_i8_gemm_f32 fc1 failed rc=N`）、epilogue 走 **`launch_fused_mlp_epilogue_tile_f32in`**（epilogue body 改 `template <typename TIn> …_impl`，bf16/float 兩個 entry point，`__hip_bfloat16` 版行為不變）；**fc2 維持 `xpu_i8_gemm_bf16`**（delta bf16 同 ref 一致）；`mlp_workspace_bytes` fc1 改 f32（2× bf16）。**`f32_fc1_output=false`（`P67_F32_FC1_OUT=0` 或 `--bf16-fc1`）完整回 p66 bf16-fc1 路徑（canary）；scalar fallback / KV / toggles default / validated dense path 未改。** |
| **compile/link（icpx 2026.2.1 + dnnl 2026.1.1）** | `p67_build_minharness.sh`（flags 與 p66 完全相同）：preflight rc=0、native rc=0、**0 errors、0 warnings**（build logs 空檔 d41d8cd9…）；md5：native **b62221b6195f2b10db3c5f674fbdf57f**、preflight **edc764841b99688d1d5118fe2725a7d9**；src `dit_perf_opt.cpp` **c565fe4df0d354df981a5573ece995f8**（p66 a12a5a8d…）、harness **2f91475113cc3effe0196d365c52e678**（p66 9c81b758…）、hpp **dbf5f2f4383796e5f92d50a287e61790**（p66 66a1d376…）、`xpu_i8_gemm.cpp` **6bbea47fa37c8d86cf7b27d06ea023ab**（同工作樹，未改）。native `nm \| grep -ci __asan`=**0**、`strings \| grep -ci DeviceSanitizer`=**0**；preflight ASan syms=**688**；`nm -C` → `T xpu_i8_gemm_bf16`（0x4218e0）、**`T xpu_i8_gemm_f32`（0x422480）**；`ldd native \| grep -ci dnnl`=1。**無 compile error 要修**（p66 已修好 bot-2 碼）。 |
| **ASan `--no-gpu` preflight（CPU only）** | `RROWS=1 SEQ=128 SP=128` → **rc=0、wall 1.511 s**、ref_kv ok=1 152.9 ms、ref_mlp ok=1 304.6 ms、gate failures=0（log 53a5c47f…）。`RROWS=64 SEQ=128 SP=128 REHEARSE=1 DUMP_ROWS=1` → **rc=0、wall 30.408 s**（ref_kv 9,777 ms、ref_mlp 19,514 ms；CPU only）、**REHEARSE kv tile=5 / mlp tile=1、bounds ok=1**、`REHEARSE launches: kv=922 (prologue + 896 GEMM chunks + 13 RoPE) mlp=128`、gate failures=0（log 6128837f…）。**reject-test**（ASan binary `--no-gpu --reject-test --R 1 --S 8`）：**7/7 PASS、failures=0**（log 620a0a93…）。無 queue、無 device、無 GPU。 |
| **B70 baseline（run 前；06:48:26Z + gate.log 06:48:35Z）** | engine_resets=**0**、oops=**0**、oom=**0**、zombies=**0**、healthy=**3**（open-webui、artex-postgres-1、artex-docker-socket-proxy-1；artex / artex-gateway / juice-shop up）；GPU util **0%**、Compute Engines 0%、mem **228 MiB**、power 58 W、temp 43–44 °C、freq 1200 MHz；xpu-smi ps No data；MemAvailable **29,025–29,072 MiB**；uptime 1:54（同 12:54 開機）；無殘留 xpu_p6* process。**baseline clean（resets 0 / Oops 0 / OOM 0 / zombies 0）→ 允許跑。** |
| **正式 scripted gated run `minharness_mlp_R64_p67`** | `cd /tmp/xuan-xpu-p67 && bash ./p67_run_minharness.sh minharness_mlp_R64_p67 300 64 0 128 128 0` → 06:48:35Z–06:48:38Z。**rc=0、wall 1.316340797 s、GATE: PASS、gate failures=0**。`fused_kv ok=1 err='' launches=39 wall_ms=232.942`、`fused_kv xmx=1 xmx_calls=13 xmx_rc=0 rope_launches=13 gemm_impl='jit:gemm:any'`；`fused_mlp ok=1 err='' launches=256 wall_ms=482.482`、`fused_mlp xmx=1 xmx_calls=128 xmx_rc=0 epilogue_launches=64 gemm_impl='jit:gemm:any'`。ref_kv 23.155 ms、ref_mlp 46.048 ms（Lt=1）、H2D 36.6 ms、memsets 0.5 ms、D2H qkv 0.4 ms、D2H delta 0.2 ms。 |
| **gate 值（harness.log）** | KV q **PASS** relL2 **2.908220e-03** / maxabs 1.562500e-02 / cos 0.99999578 / finite 1 / n=458752；KV k **PASS** **2.862497e-03** / 1.757812e-02 / 0.99999590 / 1 / n=7168；**KV v PASS 1.724066e-03** / 1.562500e-02 / 0.99999851 / 1 / n=7168；**MLP delta PASS 1.149935e-04** / 8.000000e+00 / 0.99999999 / 1 / n=5376。ALLROWS finite q=1 k=1 v=1 rows=64；ALLROWS finite delta=1 rows=64。all-rows nz：q 458,751/458,752、k 458,751/458,752、v 458,747/458,752、delta 344,063/344,064。**與 Phase 65 validated 的值逐位相同**（p66 的 KV v 1.3729 / MLP 8.5088e-3 FAIL 已消失）。 |
| **monitor（0.5 s xpu-smi + host mem；4 samples）** | 06:48:35.94Z 0% / 228 MiB / 58 W / 44 °C → 06:48:36.77Z 0% / 668 MiB（H2D）/ 58 W → **06:48:37.56Z util 100% / Compute Engines 100% / mem 859 MiB / 97 W / 45 °C / 2800 MHz** → 06:48:38.34Z 0% / 228 MiB（收尾即回 idle）/ 65 W（max 66）/ 44 °C / 2000 MHz。VRAM peak **859 MiB** ≪ 28 GiB、power peak **97 W**、temp peak 45 °C、freq 2800 MHz。host MemAvailable **min 28,626 MiB**（host_mem.log；baseline 29,072、收尾 28,909）→ headroom 充足。 |
| **health（跑後 06:48:38Z gate.log、06:49:07Z）** | `RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`、healthy 3→3；leftover p67 procs=0；GPU util 0%、mem **228 MiB**（收尾即回收，無 415 殘留）、power 58–59 W、temp 43 °C、freq 1200 MHz、xpu-smi ps No data；uptime 1:55（同開機，無 reboot/poweroff）；`/tmp/xuan-xpu-p66` src a12a5a8d… / native 9b0f7627… / p66_run_minharness.sh 29c8e771… / run p66 harness.log 7e64cef7… 未變；`/tmp/xuan-xpu-p67` 保留。**無事故；無 retry；無第二個 shape/run。** |
| **剩餘（Phase 68）** | PASS 之後才可以做：`P66_PROFILE=1` 量 prologue/gemm/rope/epilogue 分段（本階段 run 冇開 profile，依規則唔加未驗證 optimizations 喺同一 run）；MLP tile=1（epilogue SLM 115,712 B/row → 改細 SLM 或分塊 → R_t>1）同 KV tile=5（13 slices 序列化）嘅 tile/launch 優化，令 fused_kv/fused_mlp 接近 dense/omni（外鄉人預期 3–8 / 8–25 ms；本 run 232.9 / 482.5 ms）；fused A/B vs dense/omni；R=8192 p10 end-to-end（p10 未 wire `P10_USE_FUSED_*`）；attention micro-opt（NIMNIM old sidecar）；p50c/d/e；av-vd / video-vae-encode；B18/B19（owner 項）；phase51-integration.patch 對真 tree。 |

---

## 1. 背景 / 本階段目標（item 236）

- Phase 66 partial（`XPU_PORT_PHASE66.md`）：XMX/oneDNN fused KV/MLP compile/link OK（icpx 2026.2.1 + dnnl 2026.1.1；native 0 ASan syms、preflight 688）；唯一一次 R=64 run rc=1、gate failures=2（KV v relL2 1.3729/cos 0.0074；MLP delta relL2 8.5088e-3/cos 0.99996）；KV q/k PASS 2.908e-3/2.862e-3（同 p65）；fused_kv 263.2 ms、fused_mlp 480.0 ms（p65 scalar 5766.4 ms）；xmx_calls 13/128、xmx_rc=0、impl `jit:gemm:any`；resets 0→0、Oops 0、OOM 0、zombies 0、healthy 3、VRAM peak 856 MiB、host avail min 28,661 MiB。**根因（靜態已定位）**：(a) bot-2 交付的 `ref_kv_projection` V index 寫錯 `vrow[d]`（validated p65 ref 是 `vrow[h*D+d]`；device V 正確）；(b) XMX fc1 GEMM 是 oneDNN bf16-output GEMM，但 host ref 用 f32 → intermediate bf16 rounding 超 3e-3 gate。
- **本階段目標**：copy p66→p67 tree（不改 p66/p65/validated tree、bot-2/NIMNIM 原檔、不 commit）；修 (a)(b)；rebuild native+ASan（icpx -fsycl、oneDNN 2026.1 link；記錄 rc/errors/warnings/md5、native 0 ASan syms/ASan 688）；ASan `--no-gpu` preflight rc=0（timeout ≤60 s）；rehearse R64/reject-test；**只跑一次** gated native R=64 run（新 tag `minharness_mlp_R64_p67`、timeout INT300+45 s grace、單 process/queue/handle、VRAM<28 GiB、host RAM headroom、unbuffered、monitor/gate 完整）；更新 `XPU_PORT_PHASE67.md`、`xpu/phase67/patches/`、`samples/p67_minharness/`；**任何 fail/timeout/segfault/reset(0→1)/Oops/OOM/SSH hang 立即停手、不 retry、不跑其他 shape**；不 commit。
- 安全規則（不變）：B70 開機、GPU idle、owner healthy；**保持開機，不要 poweroff/reboot**；**單 process/queue/handle**；timeout INT 優先 + 45 s drain grace；VRAM <28 GiB；host RAM headroom；模型唯讀；不改 owner/系統/容器；不 commit；**任何 kernel launch ≤ 98,304 WI**；任何 segfault/timeout/reset(0→1)/Oops/OOM/SSH hang 立即停手、不 retry、不 sysfs reset。

---

## 2. 靜態分析：p66→p67 兩個 parity 修復

### 2.1 tree 準備

- `/tmp/xuan-xpu-p67` = `cp -a /tmp/xuan-xpu-p66`（B70；包含 p66 bin / src / include / runs / logs / scripts / `src/xpu_i8_gemm/`）；copy 後 md5 與 p66 相同（`dit_perf_opt.cpp` a12a5a8d…、hpp 66a1d376…、harness 9c81b758…、`xpu_i8_gemm.cpp` 6bbea47f…）。**p66 tree 未改**（p66 run log 7e64cef7…、native 9b0f7627…、src a12a5a8d… 全數未變）；p65/p64 未改。
- 三個 p67 scripts 由 p66 scripts 以 sed 改目錄/binary/tag 名生成（`p67_build_minharness.sh`、`p67_preflight.sh`、`p67_run_minharness.sh`；diff 見 `xpu/phase67/patches/p67_{build_minharness,preflight,run_minharness}_script.patch`）：build flags / timeout / monitor / gate / baseline 檢查全部不變。
- 唯讀對照：worktree `xpu/src/xpu_i8_gemm.cpp`（md5 6bbea47f…，與 `/tmp/xuan-xpu-p67/src/xpu_i8_gemm/xpu_i8_gemm.cpp` 相同）、`samples/p66_minharness/tree/*`（p66 adapted）、`xpu/phase66/patches/*`。

### 2.2 修復 (a)：`ref_kv_projection` V index（host reference only）

- p66 adapted `dit_perf_opt.cpp` L634–635：`v_persistent[orow * inner + h * D + d] = (__hip_half)(vrow[d] * vscale);  // FIX C1: vrow[d], not vrow[h*D+d]`；`vrow = qrow + 2*inner`（qrow 係 row 起點，**冇** head offset）→ 對每個 head h 都攞同一段 V 頭 0（head-0 V 重複）→ 同正確 device V 逐元素配對錯位 → relL2 1.3729、cos 0.0074（p66 run）。p65 validated ref 係 `vrow[h*D+d]`。
- p67：`v_persistent[orow * inner + h * D + d] = (__hip_half)(vrow[h * D + d] * vscale);  // PHASE67: vrow[h*D+d] (p65 validated ref; vrow is the V-segment base, no head offset)`。**1 行**。
- **device V 不變**：kernel 3 `launch_qk_rmsnorm_rope_gather_tile` 內 `const T* qrow = qkv + r*qkv_combined + h*D; const T* vrow = qrow + 2*inner; v_out[orow*inner + h*D + d] = (__hip_half)(vrow[d] * vscale);  // FIX C1: vrow[d]`——`qrow` 已含 `h*D`，`vrow[d]` 等於 ref 的 `vrow[h*D+d]`。**phase66 的 C1 註解（kernel 3）保留，未改。**
- 預期：V gate 回 p65 validated 1.724066e-03（cos 0.99999851）；本 run 實測 **1.724066e-03 / 0.99999851 / maxabs 1.5625e-2 / finite=1 / n=7168 → PASS**（逐位同 p65）。KV q/k 也逐位同 p65/p66（2.908220e-03 / 2.862497e-03）。

### 2.3 修復 (b)：MLP fc1 GEMM 改 f32 output（`xpu_i8_gemm_f32`）

**研判（為何 f32 fc1）**：p66 XMX MLP 的 fc1 = `xpu_i8_gemm_bf16`（oneDNN `dst_dt=2` bf16 → 單次 bf16 RNE cast）；epilogue 讀 bf16 → SwiGLU → ConvRot → rowwise quant → fc2（bf16）。host ref `ref_mlp_swiglu` 用 `gemm_i8_reference`（int64 acc → **f32**）→ SwiGLU f32 → ConvRot f32 → quant → fc2 f32 → 最後才 bf16 cast delta。fc1 的 bf16 舍入（~1.6e-3 relL2）經 SwiGLU 放大 → delta 8.51e-3 > 3e-3 gate（p66）。**fc1 改 f32 output**：設備同 ref 都係「int8 dot（FP32 XMX dot acc）→ f32 → SwiGLU（f32）→ ConvRot（f32）→ rowwise quant（int8）→ fc2（int8 dot，f32 acc）→ bf16 delta」——中間再無 bf16 舍入；fc2 維持 bf16（delta bf16 同 ref 一致，兩邊都係最後一次 cast）→ 預期 delta ~ p65 的 1.1499e-4 級。

**API / link / CMake / adaptation（實作細節）**：

1. **`xpu/src/xpu_i8_gemm.cpp` 零改動**（p67 tree `src/xpu_i8_gemm/xpu_i8_gemm.cpp` md5 6bbea47f… = worktree）。其 `extern "C"` 段早已有：
   ```
   int xpu_i8_gemm_f32(const int8_t* a_i8, const int8_t* w_i8, const float* a_scale,
                       const float* w_scale, int w_scale_scalar, const float* bias,
                       float* out_f32, int64_t M, int64_t K, int64_t N, sycl::queue* q,
                       const char** impl_out);
   ```
   → `run_gemm(..., dst_dt=0)`：`DT::f32` dst（`dnnl::memory::desc({M,N}, DT::f32, format_tag::ab)`），其餘 attr 同 bf16 版（`set_scales(SRC,(1<<0)|(1<<1),{1,K},f32)`、`set_scales(WEIGHTS,(1<<1),{},f32)`、`set_fpmath_mode(any,true)`）；primitive cache key 含 `dst_dt`（0 vs 2 唔會撞）；`impl_out` 同 `jit:gemm:any`。**冇 bias/res_scale**（`bias`, `res_scale=nullptr`）；`w_scale_scalar=0` → w_scale 係 per-N `wfc1.scale[2*ffn]`。
2. **header（`dit_perf_opt.hpp`）**：在 namespace `xpu_dit_perf_opt` 內加 `extern "C" int xpu_i8_gemm_f32(const int8_t*, const int8_t*, const float*, const float*, int, const float*, float*, int64_t, int64_t, int64_t, sycl::queue*, const char**);`（同 `xpu_i8_gemm_bf16` 做法；C linkage 宣告唔可以帶冇 C linkage 嘅 SYCL 型別，所以要喺 namespace 內 extern "C"；符號名 `xpu_i8_gemm_f32`，與 xpu_i8_gemm.cpp 定義一致；`sycl::queue*` 係同一 typedef）。**冇改 `xpu_i8_gemm_bf16` 宣告、冇改 p10 API 簽名。**
3. **config toggle**：`DitPerfOptConfig::f32_fc1_output = true;`（新欄位，置於 `use_xmx_gemm` 後；只在 `use_xmx_gemm==true` 時 consult）。dense validated path 用 DitPerfOptConfig 其他欄位、fused toggles default off 不變；`use_xmx_gemm` default true 不變。
4. **MLP wrapper（`launch_fused_mlp_swiglu`）**：`const bool fc1_f32 = cfg.use_xmx_gemm && cfg.f32_fc1_output;` → 分配 `d_fc1_f32 = sycl::malloc_device<float>(R * fc1_combined)`（fc1_f32 時唔再分配 bf16 `d_fc1`）；fc1 呼叫 `xpu_i8_gemm_f32(d_qi8 + r0*hidden, w.wfc1.weight, d_qscale + r0, w.wfc1.scale, 0, nullptr, d_fc1_f32 + r0*fc1_combined, rows, hidden, fc1_combined, &q, &impl)`；`result->xmx_gemm_calls += 1`、`xmx_rc`、`gemm_impl`、`prof_gemm_ms` 同之前；rc!=0 → free 所有 scratch、`err = "mlp: xpu_i8_gemm_f32 fc1 failed rc=N"`、`return false`（fail-closed，p66 同語義）；`else if (cfg.use_xmx_gemm)` = p66 `xpu_i8_gemm_bf16` fc1（canary/回退）；`else` scalar tiled 不變。epilogue：`fc1_f32 ? launch_fused_mlp_epilogue_tile_f32in(q, d_fc1_f32 + r0*fc1_combined, …) : launch_fused_mlp_epilogue_tile(q, d_fc1 + r0*fc1_combined, …)`；fc2 不變（`xpu_i8_gemm_bf16`，輸出 delta_out bf16）；所有 free 路徑改 `if (d_fc1) …; if (d_fc1_f32) …`（null-safe）。
5. **epilogue kernel**：`detail_kernels::launch_fused_mlp_epilogue_tile_impl<TIn>`（`template <typename TIn>`；`TIn` = `__hip_bfloat16` 或 `float`；kernel 內 `float gv = static_cast<float>(fc1r[k]); float uv = static_cast<float>(fc1r[ffn+k]);`——bf16 版逐一 cast 同 p66 相同，float 版 direct read）→ 兩個 entry point：`launch_fused_mlp_epilogue_tile(bf16)`（行為不變）與 **`launch_fused_mlp_epilogue_tile_f32in(float)`**。SLM/WI/公式全同：1 WG/row、WG_SIZE=256、SLM `(ffn*2 + g)*4 = 115,712 B/WG`（wrapper 以 115,712 B/row 計 → tile=1）、WI = rows×256 ≤ 98,304、SwiGLU+ConvRot(butterfly)+rowwise quant（`nearbyint`、clamp ±127、scale=max/127）同 p66 完全一樣（只係 input dtype）。
6. **workspace**：`mlp_workspace_bytes` fc1 項 `R*2*ffn*2` → `R*2*ffn*4`（f32；R=64、2*ffn=28672 → 64×28672×4 = 7,340,032 B vs bf16 3,670,016 B；`kv_workspace_bytes` 不變）。harness 冇 call `mlp_workspace_bytes`（未用此 function 分配），記錄於 docs。
7. **harness**：`CaseCfg.f32_fc1 = true`；`cfg.f32_fc1_output = cc.f32_fc1`；`--bf16-fc1` flag、`P67_F32_FC1_OUT=0` env（回 p66 bf16 fc1 路徑）；其他 argv、gate（3e-3）、報表行、`fused_kv xmx=…`/`fused_mlp xmx=…` 行不變。**冇改 gate 定義、冇改 ref f32 中間、冇放寬 parity**（gate 仍係 3e-3、ref 仍 f32 int64 acc；fc1 改 f32 後設備與 ref 同一中間精度）。
8. **CMake / link**：tree 用 icpx 命令行 build（`p67_build_minharness.sh`），flags 同 p66：`icpx -fsycl -O2 -g -std=c++20 -I include -I include/xpu_dit_perf_opt -I src src/xpu_p57_fused_small_test.cpp src/dit_perf_opt.cpp src/xpu_i8_gemm/xpu_i8_gemm.cpp -I /opt/intel/oneapi/dnnl/2026.1/include -L /opt/intel/oneapi/dnnl/2026.1/lib -ldnnl -Wl,-rpath,/opt/intel/oneapi/dnnl/2026.1/lib -o bin/xpu_p67_minharness_native`（preflight 加 `-fsanitize=address -O0 -g -fno-omit-frame-pointer`）。`xpu_i8_gemm_f32` 由同一 TU（xpu_i8_gemm.cpp）export → 無新 link 依賴（同 dnnl/sycl）。**沒有 CMake 改動**（worktree `xpu/CMakeLists.txt`、`xpu/phase10/*` 未改；p10 未 wire fused toggles 仍）。
9. **fallback / 其他路徑**：`--scalar-gemm`/`P66_SCALAR_GEMM=1`（use_xmx_gemm=false）→ `fc1_f32=false` → scalar tiled bf16 fc1 + bf16 epilogue（p66 行為，未改）；`P67_F32_FC1_OUT=0`/`--bf16-fc1` → p66 bf16 fc1 路徑（canary；本階段**未跑** GPU canary，依規則只 run 一次；p66 run 的 8.5088e-3 係此路徑的已知結果）。**KV 路徑（qkv GEMM bf16 + RoPE）完全不改**（q/k PASS 2.908e-3/2.862e-3 不變；V device 不變、ref 修好）。**validated dense path / p10 / p5 / toggles default 未改。**
10. **未加任何未驗證 optimization**：`P66_PROFILE` 未開（env unset），tile 仍 kv=5 / mlp=1，toggles default off；只修 parity。

### 2.4 與 p66 的 diff 摘要（`xpu/phase67/patches/p67_*_fix.patch`；已 `patch -p1 --dry-run` 對 p66 tree PASS）

| hunk（`p67_dit_perf_opt_fix.patch`） | 內容 |
|---|---|
| @@ -389 / `mlp_workspace_bytes` | fc1 bf16 → f32（`R*2*ffn*4`）|
| @@ -632 / `ref_kv_projection` | `vrow[d]` → `vrow[h * D + d]`（+ 註解）|
| @@ -1043 / wrapper 註解 | `fc1 GEMM xpu_i8_gemm_f32 (PHASE67 f32 output) or xpu_i8_gemm_bf16` |
| @@ -1101 / wrapper scratch | `fc1_f32 = cfg.use_xmx_gemm && cfg.f32_fc1_output`；`d_fc1`/`d_fc1_f32` 條件分配；err 路徑/null-safe free |
| @@ -1133 / wrapper fc1 | 新 `if (cfg.use_xmx_gemm && fc1_f32)` → `xpu_i8_gemm_f32`；`else if (cfg.use_xmx_gemm)` = p66 bf16；err 字串 `mlp: xpu_i8_gemm_f32 fc1 failed rc=` |
| @@ -1169 / wrapper epilogue | `fc1_f32 ? launch_fused_mlp_epilogue_tile_f32in(...) : launch_fused_mlp_epilogue_tile(...)` |
| @@ -1196 / fc2 err 路徑 | `if (d_fc1)`/`if (d_fc1_f32)` null-safe free |
| @@ -1214 / cleanup | 同上 |
| @@ -1751 / epilogue | `launch_fused_mlp_epilogue_tile_impl<TIn>` template；`launch_fused_mlp_epilogue_tile`（bf16）+ `launch_fused_mlp_epilogue_tile_f32in`（float）entry points |
| `p67_dit_perf_opt_hpp_fix.patch` | 加 `extern "C" int xpu_i8_gemm_f32(...)` 宣告；`DitPerfOptConfig::f32_fc1_output = true`；`launch_fused_mlp_epilogue_tile_f32in` 宣告 |
| `p67_harness_fix.patch` | `CaseCfg.f32_fc1`、`cfg.f32_fc1_output`、`--bf16-fc1`、`P67_F32_FC1_OUT` |

---

## 3. build / ASan 預檢 / CPU 靜態測試 / baseline

### 3.1 build（icpx 2026.2.1；`p67_build_minharness.sh`，B70 `/tmp/xuan-xpu-p67`）

| 項目 | 命令/結果 |
|---|---|
| ASan preflight build | `icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer -I include -I include/xpu_dit_perf_opt -I src src/xpu_p57_fused_small_test.cpp src/dit_perf_opt.cpp src/xpu_i8_gemm/xpu_i8_gemm.cpp -I $DNNL_INC -L $DNNL_LIB -ldnnl -Wl,-rpath,$DNNL_LIB -o bin/xpu_p67_minharness_preflight` → **rc=0、0 errors、0 warnings** |
| native build | 同命令去 sanitizer、`-O2 -g`、`-o bin/xpu_p67_minharness_native` → **rc=0、0 errors、0 warnings** |
| md5 | native **`b62221b6195f2b10db3c5f674fbdf57f`**、preflight **`edc764841b99688d1d5118fe2725a7d9`**；src `dit_perf_opt.cpp` **c565fe4df0d354df981a5573ece995f8**、harness **2f91475113cc3effe0196d365c52e678**、hpp **dbf5f2f4383796e5f92d50a287e61790**、`xpu_i8_gemm.cpp` **6bbea47fa37c8d86cf7b27d06ea023ab**（未改）；build logs 空檔（`d41d8cd9…` = 0 errors/0 warnings）。 |
| 非 ASan 確認 | native：`nm \| grep -ci __asan`=**0**、`strings \| grep -ci DeviceSanitizer`=**0**；preflight `nm \| grep -ci __asan`=**688**。 |
| 符號 | `nm -C bin/xpu_p67_minharness_native \| grep -i xpu_i8_gemm` → `T xpu_i8_gemm_bf16`（0x4218e0）、**`T xpu_i8_gemm_f32`（0x422480）**；`nm \| grep -c xpu_i8_gemm_f32`=1；`ldd \| grep -ci dnnl`=1。 |
| p66/p65/p64 樹未改 | `/tmp/xuan-xpu-p66`：src a12a5a8d…、native 9b0f7627…、`p66_run_minharness.sh` 29c8e771…、run harness.log 7e64cef7…（同 Phase 66 記錄）；`/tmp/xuan-xpu-p65` 存在、未改。p67 tree 為新目錄。 |
| compile 修復 | **無**——p67 對 p66 tree 只有上面三個檔的改動，第一次 build 即 rc=0、0 err/0 warning（冇要再修）。 |

### 3.2 ASan `--no-gpu` preflight（CPU only，無 queue/device）

- `RROWS=1 SEQ=128 SP=128 LOG=logs/preflight_nogpu_R1_p67.log bash ./p67_preflight.sh` → argv `--no-gpu --mlp --R 1 --S 128 --Sp 128`；**rc=0、wall 1.511 s**；ref_kv ok=1 host_ms=152.855、ref_mlp ok=1 host_ms=304.564；`SUMMARY: gate failures=0`；log md5 `53a5c47f9dc2378888ef37ad6b91e30c`。**冇 ASan 報告**（ASAN_OPTIONS halt_on_error=1、handle_segv/abort=1）。
- `RROWS=64 SEQ=128 SP=128 REHEARSE=1 DUMP_ROWS=1 LOG=logs/preflight_rehearse_R64_p67.log bash ./p67_preflight.sh` → argv `--no-gpu --mlp --R 64 --S 128 --Sp 128 --rehearse --dump-rows`；**rc=0、wall 30.408 s**（ASan + `--no-gpu` host ref Lt=R=64：ref_kv 9,777 ms、ref_mlp 19,514 ms；CPU only）；`REHEARSE R=64 S=128 Sp=128 row_offset=0: kv tile=5 (prologue 256 WI + 23552 B SLM/row, RoPE 56 WI/row); mlp tile=1 (256 WI + 72704 B SLM/row)`；`REHEARSE launches: kv=922 (prologue + 896 GEMM chunks + 13 RoPE) mlp=128; bounds ok=1`；KV slices `[0,5)…[60,64)` offset 表正確；`SUMMARY: gate failures=0`；log md5 `6128837f853480a60bbe67b73c6d1561`。**（rehearse 印的 mlp SLM/row 72,704 係 harness 式；wrapper 實際以 epilogue 115,712 B/row 計 → tile=1 相同；無影響。）**
- reject-test：`ASAN_OPTIONS=detect_leaks=0:halt_on_error=1:abort_on_error=0 timeout -k 30 --signal=INT 60 ./bin/xpu_p67_minharness_preflight --no-gpu --reject-test --R 1 --S 8` → **7/7 PASS、`REJECT tests: failures=0`、rc=0、`SUMMARY: gate failures=0`**（kv null x_chunk / mlp null x_chunk / kv missing weights / kv row_offset<0 / kv row_offset+R>Sp / mlp ffn too large / mlp fc1/fc2 layout mismatch；log md5 `620a0a935f40637d7442d041ade0a0bc`）。
- 備註：`--no-gpu` 模式不會呼叫 `xpu_i8_gemm_f32`/`bf16`（无 device/queue）；XMX GEMM 路徑僅在 B70 device run 觸發。**ASan 下 host 端 3 條新路徑（V ref 修、f32 workspace）冇 ASan 報告**；device 路徑（f32 GEMM + f32 epilogue）只有 native run 驗證（ASan binary 不上 GPU，照規則）。

### 3.3 B70 baseline（run 前；06:48:26Z 手動、gate.log 06:48:35Z）

- `engine_resets=0`、`oops=0`、`oom=0`、`zombies=0`、`healthy=3`（open-webui / artex-postgres-1 / artex-docker-socket-proxy-1；artex-artex-gateway-1 / artex-artex-1 / juice-shop up）。
- GPU：util **0%**（Compute Engines 0%）、mem **228 MiB**、power 58 W、temp 43–44 °C、freq 1200 MHz；`xpu-smi ps` No data。
- Host：MemAvailable 29,025–29,072 MiB（total 31,852、used 2,779–2,826、buff/cache 2,403）；uptime 1:54（同 12:54 開機）；無殘留 xpu_p6* process。**baseline clean（resets 0 / Oops 0 / OOM 0 / zombies 0）→ 允許跑。**

---

## 4. 單次正式 scripted gated R=64 run（`minharness_mlp_R64_p67`）— GATE PASS

### 4.1 命令與設定

```
cd /tmp/xuan-xpu-p67 && bash ./p67_run_minharness.sh minharness_mlp_R64_p67 300 64 0 128 128 0
```
內部：`timeout -k 45 --signal=INT 300 /tmp/xuan-xpu-p67/bin/xpu_p67_minharness_native --mlp --R 64 --mlp-blocks 0 --S 128 --Sp 128 --row-offset 0 --dump-rows > runs/minharness_mlp_R64_p67/harness.log 2>&1`。
- 單 process / 單 queue（in-order）/ 單 handle；native binary（非 ASan）；unbuffered stdout；stdout 導向 log。
- 時間：06:48:35Z 啟動 → 06:48:38Z 結束（wall 1.316 s）；gate after 06:48:38Z。**只此一次**；`--mlp-blocks 0`；無其他 shape、無第二 run、無 retry。
- env_snapshot：bin md5 b62221b6…、src 2f914751…、module c565fe4d…、hpp dbf5f2f4…、`ASAN_OPTIONS=<unset>`、`P66_PROFILE=<unset>`、`P66_SCALAR_GEMM=<unset>`、`P67_F32_FC1_OUT=<unset>`（→ fc1 f32 default on）、argv 如上、g++ 13.3.0、icpx 2026.2.1.20261118（log 37e17a13…）。
- **注意**：`P66_PROFILE` 冇開（依規則先修 parity、唔加 optimizations 喺同一 run）→ 分段 ms 未收（fused_kv/fused_mlp wall 有）；Phase 68 可量。

### 4.2 結果（`runs/minharness_mlp_R64_p67/harness.log`，md5 132294db…；原文重點）

```
[harness] asan_build=0 no_gpu=0 run_mlp=1 suite=0 R=64
queue device: Intel(R) Arc(TM) Pro B70 Graphics
queue device type: 3, max work-group size: 1024

===== case R=64 S=128 Sp=128 row_offset=0 (hidden=5376 inner=7168 ffn=14336) ref_rows=1 =====
ref_kv(h_dlw) ok=1 err='' host_ms=23.155
ref_mlp(h_dlw) ok=1 err='' host_ms=46.048
[STAGE] H2D copies BEGIN (budget 10000 ms)   END 36.6 ms
[STAGE] device memsets BEGIN (budget 2000 ms) END 0.5 ms
pointer audit OK: host dlw=0x7ffe4c078720 device dlw=0x7ffe4c078650 (disjoint; host->ref, device->wrapper)
[STAGE] fused_kv device BEGIN (budget 60000 ms)  END 232.9 ms
fused_kv ok=1 err='' launches=39 wall_ms=232.942
fused_kv xmx=1 xmx_calls=13 xmx_rc=0 rope_launches=13 gemm_impl='jit:gemm:any'
[STAGE] D2H q/k/v BEGIN (budget 5000 ms)     END 0.4 ms
STAGE q_out row0 nz=7168/7168 maxabs=3.404297e+00 l2=5.424156e+01
STAGE k_out row_offset nz=7168/7168 maxabs=3.734375e+00 l2=5.405575e+01
STAGE v_out row_offset nz=7168/7168 maxabs=5.968750e+00 l2=1.020646e+02
STAGE ref q row0 nz=7168/7168 maxabs=3.404297e+00 l2=5.424742e+01
STAGE ref k row_offset nz=7168/7168 maxabs=3.716797e+00 l2=5.405736e+01
STAGE ref v row_offset nz=7168/7168 maxabs=5.976562e+00 l2=1.020600e+02
STAGE q_out all_rows nz=458751/458752 maxabs=5.140625e+00 l2=4.456000e+02
STAGE k_out all_rows nz=458751/458752 maxabs=4.332031e+00 l2=4.348630e+02
STAGE v_out all_rows nz=458747/458752 maxabs=7.000000e+00 l2=8.121288e+02
STAGE ref_v gated_rows nz=7168/7168 maxabs=5.976562e+00 l2=1.020600e+02
ALLROWS finite q=1 k=1 v=1 rows=64
KV q             relL2=2.908220e-03 maxabs=1.562500e-02 cos=0.99999578 finite=1 n=458752 gate=PASS
KV k             relL2=2.862497e-03 maxabs=1.757812e-02 cos=0.99999590 finite=1 n=7168 gate=PASS
KV v             relL2=1.724066e-03 maxabs=1.562500e-02 cos=0.99999851 finite=1 n=7168 gate=PASS
[STAGE] fused_mlp device BEGIN (budget 120000 ms) END 482.5 ms
fused_mlp ok=1 err='' launches=256 wall_ms=482.482
fused_mlp xmx=1 xmx_calls=128 xmx_rc=0 epilogue_launches=64 gemm_impl='jit:gemm:any'
[STAGE] D2H delta BEGIN (budget 5000 ms)      END 0.2 ms
ALLROWS finite delta=1 rows=64
STAGE delta_out all_rows nz=344063/344064 maxabs=5.568000e+03 l2=5.562095e+05
STAGE ref_delta gated_rows nz=5376/5376 maxabs=4.576000e+03 l2=6.956917e+04
MLP delta        relL2=1.149935e-04 maxabs=8.000000e+00 cos=0.99999999 finite=1 n=5376 gate=PASS
RESULT R=64: kv[q k v] relL2 2.908220e-03 2.862497e-03 1.724066e-03 | mlp relL2 1.149935e-04 | model wall kv=232.9ms mlp=482.5ms ref_kv=23.2ms ref_mlp=46.0ms | finite q=1 k=1 v=1 mlp=1

SUMMARY: gate failures=0
```

### 4.3 gate / timing / launches / 註記

| 項目 | 值（本次 p67 run） | Phase 66（p66 run，對照） | Phase 65 validated |
|---|---|---|---|
| rc | **0** | 1（gate fail） | 0 |
| wall（timeout 計時） | **1.316340797 s** | 1.386066318 s | 6.744893968 s |
| SUMMARY gate failures | **0** | 2 | 0 |
| KV q relL2 / maxabs / cos / finite / gate | **2.908220e-03** / 1.562500e-02 / 0.99999578 / 1 / **PASS** | 同（PASS） | 同 |
| KV k | **2.862497e-03** / 1.757812e-02 / 0.99999590 / 1 / **PASS** | 同（PASS） | 同 |
| KV v | **1.724066e-03** / 1.562500e-02 / 0.99999851 / 1 / **PASS** | 1.372898e+00 / 7.498047e+00 / 0.00739880 / 1 / FAIL | 1.724066e-03 / 1.5625e-2 / 0.99999851 / 1 / PASS |
| MLP delta relL2 / maxabs / cos / finite / gate | **1.149935e-04** / 8.000000e+00 / 0.99999999 / 1 / **PASS** | 8.508803e-03 / 48.0 / 0.99996385 / 1 / FAIL | 1.149935e-04 / 8.0 / 0.99999999 / 1 / PASS |
| ALLROWS finite | q=1 k=1 v=1 rows=64；delta=1 rows=64 | 同 | 同 |
| `fused_kv` | ok=1 err='' **launches=39 wall_ms=232.942**；**xmx_calls=13 xmx_rc=0 rope_launches=13 impl='jit:gemm:any'** | launches=39 wall_ms=263.182；xmx_calls=13 rc=0 | launches=39 wall_ms=343.923（scalar） |
| `fused_mlp` | ok=1 err='' **launches=256 wall_ms=482.482**；**xmx_calls=128 xmx_rc=0 epilogue_launches=64 impl='jit:gemm:any'** | launches=256 wall_ms=479.997；xmx_calls=128 rc=0 | launches=128 wall_ms=5766.426（scalar） |
| ref_kv / ref_mlp（host，Lt=1） | 23.155 ms / 46.048 ms | 23.131 / 46.050 | 23.205 / 46.114 |
| H2D / memsets / D2H qkv / D2H delta | 36.6 ms / 0.5 ms / 0.4 ms / 0.2 ms | 57.6 / 0.5 / 0.6 / 0.2 | 47.0 / 0.7 / 0.5 / 0.1 |
| all-rows nz q / k / v / delta | 458,751/458,752 / 458,751/458,752 / 458,747/458,752 / 344,063/344,064 | 同 | 同 |
| **效能對比** | **fused_kv 232.9 ms（p66 263.2 ms；p65 scalar 343.9 ms，1.48×）**；**fused_mlp 482.5 ms（p66 480.0 ms；p65 scalar 5766.4 ms，11.95×）** | 263.2 / 480.0 ms | 343.9 / 5766.4 ms |
| gate.log | baseline 06:48:35Z → after 06:48:38Z；`RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`；healthy 3→3；avail_mib 29,072→28,909；after GPU mem **228 MiB**（收尾即回 idle）、power 89（max 89）、temp 45（max 45）、util 0%；leftover p67 procs=0 | — | — |
| gate.log md5 | f349d655e25a4a169c52fe4601e97767 | 532c1c9d… | — |
| rc.txt / wall.txt md5 | ccbcc4e4… / 0ebc0a15… | — | — |

- **兩個 parity FAIL 均消失**：KV v 1.724066e-03（PASS，同 p65 validated 逐位）、MLP delta 1.149935e-04（PASS，同 p65 validated 逐位；p66 8.5088e-3）。KV q/k 維持 2.908220e-03/2.862497e-03（不變）。**ref_v gated_rows l2 1.020600e+02 vs p66 ref 1.076527e+02**（p66 錯 ref 的 head-0 重複 l2）；device v_out l2 1.020646e+02（同 p66 device，未改）→ now 一致。
- **fc1 f32 output 的效能影響**：fused_mlp 482.482 ms（p66 bf16 fc1 480.0 ms；+2.5 ms，+0.5%，屬 run-to-run 噪聲/輸出帶寬 2× 的 xmx fc1 部分，未分段）。**仍遠慢於 dense/omni**：與 p66 相同，MLP tile=1（epilogue SLM 115,712 B/row；64 slices × (prologue + epilogue) + 128 oneDNN GEMM calls）、KV tile=5（13 slices）；oneDNN GEMM 係 primitive call（唔計 SYCL launch；`xmx_calls=13/128`）——`launches=39/256` 係 wrapper 計數（KV 39 = 13 slices × 3；MLP 256 = 64 slices × 4）。**Phase 68 要做 tile/launch 優化 + `P66_PROFILE=1` 分段。**
- **XMX f32 GEMM 驗證**：`xmx_rc=0`、`gemm_impl='jit:gemm:any'`（f32 dst 的 primitive 同 bf16 同 impl 名）、`xmx_calls=13/128`（KV qkv bf16 13 + MLP fc1 f32 64 + fc2 bf16 64 = 141 = 13+128；harness 的 `xmx_calls` 係每 wrapper 13 / 128 分別計）。**冇 device/wrapper fail-closed 觸發**（ok=1、err=''）、pointer audit OK、ALLROWS finite 全 1；無 segfault/timeout。
- **launch 計數/WI cap**：SYCL kernels：KV prologue 5×256=1,280 WI / launch、RoPE 5×56=280 WI / launch；MLP prologue 1×256 + epilogue 1×256 WI（f32 epilogue 同一 WG_SIZE=256、同一 SLM 115,712 B/WG —— **≤98,304 WI、SLM ≤131,072 B**）；oneDNN GEMM 由 oneDNN 內部 schedule，無 SYCL WI cap；**任何 kernel launch ≤98,304 WI**。
- **沒有 retry、沒有第二 run、沒有其他 shape**（依規則：只 run 一次；gate PASS 後停止，唔加 run）。

### 4.4 monitor（`runs/minharness_mlp_R64_p67/mon.log` md5 fe596582…；0.5 s 迴圈、4 samples）

| 時間（UTC） | GPU util % | Comp. Eng. % | GPU mem MiB（current；avg/min/max） | GPU power W（current；avg/max） | temp °C | freq MHz |
|---|---|---|---|---|---|---|
| 06:48:35.94 | 0 | 0 | 228（228/228/228） | 58（58/58） | 44 | 1200 |
| 06:48:36.77 | 0 | 0 | 668（575 min 482 max 668；H2D） | 58（58/58） | 44 | 1200 |
| 06:48:37.56 | **100** | **100** | **859**（859/859/859） | **97**（96/97） | 45 | 2800 |
| 06:48:38.34 | 0 | 0 | 228（收尾） | 65（65/66） | 44 | 2000 |

- **VRAM peak 859 MiB**（current 859）≪ 28 GiB target；idle 228 → 收尾 **228**（即時回收；p66 曾 415 殘留，今次即回），xpu-smi ps No data。
- host MemAvailable **min 28,626 MiB**（host_mem.log md5 2cd8cd15…；6 samples；gate baseline 29,072；收尾 28,909）→ headroom 充足。
- 收尾 GPU：util 0%、power 58–59 W、temp 43–44 °C、freq 1200 MHz（06:49:07Z）。
- **註**：run 只有 ~1.3 s（monitor 0.5 s 迴圈只 4 samples；100% util sample 1 個）；p66 開 88% 1 sample。power peak 97 W（p66 88 W；p65 90 W）、temp peak 45 °C（p66 45、p65 46）——峰值仍在正常範圍。

### 4.5 health（跑後 06:48:38Z gate.log after、06:49:07Z 手動）

- engine_resets **0→0**、oops **0→0**、oom **0→0**、zombies **0→0**；owner healthy **3**（open-webui、artex-postgres-1、artex-docker-socket-proxy-1；artex-artex-gateway-1 / artex-artex-1 / juice-shop up）。
- GPU util 0%、mem **228 MiB**、power 58–59 W、temp 43 °C、freq 1200 MHz、`xpu-smi ps` No data；無殘留 `xpu_p67_minharness` process（leftover p67 procs=0）；uptime 1:55（同 12:54 開機，**無 reboot/poweroff**）。
- `/tmp/xuan-xpu-p66`（src a12a5a8d…、native 9b0f7627…、p66_run_minharness.sh 29c8e771…、run p66 harness.log 7e64cef7…）未變；p67 樹保留（bin md5 同 build 記錄）。
- **事故：無**。冇 segfault / timeout / reset(0→1) / Oops / OOM / zombie / SSH hang；冇 retry、冇第二個 shape/run；冇 sysfs reset；冇 poweroff/reboot；冇 kill owner 容器。
- 收尾後 B70 狀態：**開機、GPU idle（util 0%、mem 228 MiB、power 58–59 W、temp 43 °C）、owner healthy 3、resets 0 / Oops 0 / OOM 0 / zombies 0**（06:49:07Z 實測）。

---

## 5. 說明 / 評述

1. **本階段最重要的成果**：兩個 parity item 已修並**正式 gated run PASS**——`minharness_mlp_R64_p67` rc=0、wall 1.316 s、gate failures=0；KV v 1.724066e-03、MLP delta 1.149935e-04（同 p65 validated 逐位）；KV q/k 不變；resets 0→0、Oops/OOM/zombies 0→0、healthy 3、無 retry/無第二 run。**fused KV/MLP 的 XMX/oneDNN 路徑首次 parity PASS**（p65 係 scalar GEMM；p66 XMX 路徑 FAIL 兩個 parity；p67 修好）。
2. **fc1 f32 output 的實現選擇**：oneDNN f32 output path **可用**（`xpu_i8_gemm_f32` 已在 xpu_i8_gemm.cpp 定義，`dst_dt=0`/`DT::f32`、同 `set_scales` + fpmath any、primitive cache 用 `dst_dt` 分 key；只需要加 header 宣告 + config toggle + f32 緩衝 + epilogue template；**`xpu_i8_gemm.cpp` 一行未改**；無新 link/CMake 依賴）。另一選項（把 gate 改成 bf16-intermediate 標準）冇採用（唔放寬 validated gate）；亦冇要改 ref 的 f32 中間。`P67_F32_FC1_OUT=0`/`--bf16-fc1` 保留 p66 bf16-fc1 路徑作 canary（本階段未上 GPU 跑 canary；p66 記錄已知 8.5088e-3）。`--scalar-gemm` fallback 未改。
3. **效能現況**：fused_kv 232.9 ms、fused_mlp 482.5 ms（p65 scalar 343.9 / 5766.4 ms）——MLP 仍與 p66 相同（tile=1 + 64 slices × 2 oneDNN calls + 64 prologue + 64 epilogue SYCL），遠慢於 dense/omni/外鄉人預期（3–8 / 8–25 ms）。**本階段唔調**（依規則先修 parity）；Phase 68 一入就開 `P66_PROFILE=1` 量 prologue/gemm/rope/epilogue 分段（`fused_kv profile_ms prologue=… gemm=… rope=…`、`fused_mlp profile_ms prologue=… gemm=… epilogue=…`）再針對 epilogue SLM（115,712 B/row → R_t=1）或 split epilogue / tile 合併、KV 13 slices 序列化做優化。
4. **fc1 f32 對效能的小影響**：482.5 vs 480.0 ms（+0.5%，噪聲級；fc1 輸出 28672×4 B/row 帶寬 2× 只在 fc1 GEMM；未分段量，Phase 68 profile 再確認）。VRAM 859 MiB vs 856（+3 MiB；d_fc1 f32 多 3.67 MB/row tile），仍 ≪ 28 GiB。
5. **V 修復的證據**：device v_out l2 1.020646e+02（p66 同值，未改）；ref_v gated_rows l2 由 1.076527e+02（p66 錯 ref，head-0 重複）→ 1.020600e+02（= device），relL2 1.3729 → 1.724066e-03（同 p65）。**device V 冇改**（kernel 3 `vrow[d]` 保留）。
6. **monitor 覆蓋**：run 只 ~1.3 s，0.5 s 迴圈 4 samples（1 個 100% util sample）；power peak 97 W、temp 45 °C、freq 2800 MHz、VRAM 859 MiB；host min avail 28,626 MiB；收尾即回 idle 228 MiB。
7. **限制**：只有 Lt=1 的 host gate（R=64 的 row-tiling 由 p64/p65 的 R=1 gate + rehearse + 本 run 的 ALLROWS finite 覆蓋；與 p65/p66 同）；`--no-gpu` preflight 唔會行 device 路徑（f32 GEMM/f32 epilogue 只在 native B70 run 驗證，ASan binary 不上 GPU 照規則）；`xmx_calls` 係 wrapper 每次呼叫計（KV 13 = 13 qkv；MLP 128 = fc1 64 f32 + fc2 64 bf16；合計 141）。**冇跑 p66 bf16-fc1 canary、冇開 P66_PROFILE、冇做 second shape**。

---

## 6. 剩餘（Phase 68 / 交接）

1. **效能 profile / tile 優化（首要）**：`P66_PROFILE=1` 跑一次（可用同 tag 新 run；單次 gated；timeout 300 s INT+45 grace）量 `fused_kv profile_ms prologue/gemm/rope`、`fused_mlp profile_ms prologue/gemm/epilogue`；針對 MLP **tile=1**（epilogue SLM 115,712 B/row：swbuf[ffn] f32 + sqbuf[ffn] f32 + groupbuf[g] — 改細 SLM（例如 sqbuf 改 f16/i8 或分塊 convrot / stream 過 SLM）令 R_t>1；或將 prologue/epilogue 合併、或 fc1/fc2 用 bf16 中間但 ref 對齊（需 gate 定義共識））；KV 13 slices（R_t=5 prologue SLM 23,552 B/row）序列化 → 加大 R_t（減少 SLM）或減少 slice 數；oneDNN GEMM call 的 `stream.wait()`/primitive 開銷（`get_state` 已 cache；M=rows per tile 細 → 考慮合併多 slice 做一個大 GEMM：qkv `[rows*?…]`）→ 目標接近 dense/omni（外鄉人預期 fused_kv 3–8 ms、fused_mlp 8–25 ms @R64）。**任何 kernel launch ≤98,304 WI、SLM ≤131,072 B。**
2. **fused A/B vs dense/omni**：fused_kv/fused_mlp vs p10 dense oneDNN GEMM（xpu_i8_gemm_bf16）與 omni 參考；relL2 對 dense（dense p10 用 bf16 intermediate → parity 標準唔同，要定義）；**R=8192** p10 end-to-end（p10 未 wire `P10_USE_FUSED_*`；weight-resident/VRAM budget：R=8192 chunk_rows）。
3. **attention 微優化（NIMNIM old sidecar）**、**p50c/d/e**、**av-vd / video-vae-encode GPU parity**、**B18/B19（owner 項）**、**phase51-integration.patch 對真 tree**。
4. **狀態**：B70 開機（uptime 1:55；同 12:54 開機）、GPU idle（util 0%、mem 228 MiB、power 58–59 W、temp 43 °C）、owner healthy 3、無 zombie、resets 0 / Oops 0 / OOM 0、`xpu-smi ps` No data；`/tmp/xuan-xpu-p67` 保留（`bin/xpu_p67_minharness_{native b62221b6…, preflight edc76484…}`、`src/{dit_perf_opt.cpp c565fe4d…, xpu_p57_fused_small_test.cpp 2f914751…, xpu_i8_gemm/xpu_i8_gemm.cpp 6bbea47f…}`、`include/xpu_dit_perf_opt/dit_perf_opt.hpp dbf5f2f4…`、`p67_*.sh`、`logs/{preflight_nogpu_R1_p67.log 53a5c47f…, preflight_rehearse_R64_p67.log 6128837f…, preflight_reject_R1_p67.log 620a0a93…, minharness_*_build.log d41d8cd9…}`、`runs/minharness_mlp_R64_p67/{env_snapshot.txt 37e17a13…, gate.log f349d655…, harness.log 132294db…, host_mem.log 2cd8cd15…, mon.log fe596582…, rc.txt ccbcc4e4…, wall.txt 0ebc0a15…}`）；`/tmp/xuan-xpu-p66`、`/tmp/xuan-xpu-p65`、`/tmp/xuan-xpu-p64` 未改；worktree `xpu/phase67/patches/`、`samples/p67_minharness/`、`XPU_PORT_PHASE67.md`；**未 commit**。

---

## 7. 檔案 / 交付

- 工作樹新增：
  - `XPU_PORT_PHASE67.md`（本檔）
  - `xpu/phase67/patches/{README.md, p67_dit_perf_opt_fix.patch, p67_dit_perf_opt_hpp_fix.patch, p67_harness_fix.patch, p67_build_minharness_script.patch, p67_preflight_script.patch, p67_run_minharness_script.patch}`
  - `samples/p67_minharness/{p67_build_minharness.sh, p67_preflight.sh, p67_run_minharness.sh, tree/{dit_perf_opt.cpp c565fe4d…, dit_perf_opt.hpp dbf5f2f4…, xpu_p57_fused_small_test.cpp 2f914751…, xpu_i8_gemm.cpp 6bbea47f…}, logs/{preflight_nogpu_R1_p67.log 53a5c47f…, preflight_rehearse_R64_p67.log 6128837f…, preflight_reject_R1_p67.log 620a0a93…}, runs/minharness_mlp_R64_p67/{env_snapshot.txt 37e17a13…, gate.log f349d655…, harness.log 132294db…, host_mem.log 2cd8cd15…, mon.log fe596582…, rc.txt ccbcc4e4…, wall.txt 0ebc0a15…}}`
- B70 `/tmp/xuan-xpu-p67` 保留（內容同上 + build logs 空檔 d41d8cd9… + `bin/xpu_p67_minharness_{native b62221b6…, preflight edc76484…}` + p64/p65/p66 舊 bin 同 runs 保留）；`/tmp/xuan-xpu-p66`、`/tmp/xuan-xpu-p65`、`/tmp/xuan-xpu-p64` 未改。bot-2/NIMNIM 原檔唯讀未改；owner venv / `~/h3-intel` / 系統套件 / 模型 / 容器未改；未 reboot/poweroff；未 commit；無私密資料。
- patch 套用驗證（B70，`/tmp/p67_apply_test`；p66 tree 三檔 → dry-run）：`p67_dit_perf_opt_fix.patch` rc=0、`p67_dit_perf_opt_hpp_fix.patch` rc=0、`p67_harness_fix.patch` rc=0（`patch -p1` 對 `samples/p66_minharness/tree/*`）；script patches 為 p66→p67 scripts 全 diff。
