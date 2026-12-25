# XPU 第七十八階段：Phase 78 radix-4 內層 m loop + bf16_round RoPE/V reconcile + bf16 fc1 Option A tiny parity gate（**reconcile + build PASS；tiny gate FAIL on KV k（k 3.45e-3 > 3e-3，v PASS 2.07e-4，MLP delta PASS via Option A 6.30e-4）；Option A bf16 fc1 實際生效；1-step fused-on 冇做（依規則停手）；0 事故；B70 健康**）

日期：2026-12-25（CST 22:38–23:00；UTC 14:38–15:00）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p78`（由 `/tmp/xuan-xpu-p77` `cp -a` 派生；**保留**）；`/tmp/xuan-xpu-p77`、`/tmp/xuan-xpu-p76`、`/tmp/xuan-xpu-p75` 未改 · bot-2 / NIMNIM 原檔唯讀 · 未改 owner venv／`~/h3-intel`／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit。

環境：B70 Arc Pro B70（256 CU）、oneAPI DPC++ 2026.2.1、oneDNN 2026.1.1、owner venv torch 2.15.0+xpu、xpu-smi 2.2.0、uptime 9:52→10:04（同 12:54 +08 開機，連續）。**pre-build baseline（22:46 CST）resets=0 / Oops=0 / OOM=0 / zombies=0 / healthy=3 / GPU idle 228 MiB / temp 41 °C / host avail 29,138 MiB / leftover=0。**

> **本階段一句話**：唯讀讀 bot-2 的 Phase 78 修正（`/home/node/.orca/bots/bot-2/xpu-dit-perf-opt.tar.gz`、`PHASE78-NOTES.md`；pre-p77 lineage、靜態未編譯）後，只把 **(a) radix-4 ConvRot 內層 `m` loop**（host + 7 個 device lane-0 站點）、**(b) `bf16_round` RoPE/V intermediate rounding**（serial + parallel 路徑，含輸出 bf16 rounding）**reconcile/port 到 p77 tree**（`dit_perf_opt.cpp` 6bbb284b… → e48882cf…；保留 p77 的 p71 WG-parallel radix-4、p76 integration/p73 warm、p69 cap、p71 WG-parallel/warm-up、fast epilogue/compact、quant contract）並在 p10 integration 加入 **Option A toggle**（`P10_FUSED_FC1_F32`，**default 0 → fused MLP fc1 bf16 output**，與 dense `xpu_i8_gemm_bf16` fc1 一致；`=1` 回舊 p67 f32 fc1 可 A/B）。`icpx -fsycl` 重建 `libp10dit.so` **rc=0 / 0 error / 4 warning（p75 原有 2 種 ×2）**，lib md5 **c3303bcaaf765e2c227e53c16e79d412**（p77 `e2da218a…` 保留為 `build/libp10dit_p77.so.bak`）。CPU parity：**scalar radix-4（含內層 m loop）== ESIMD `radix4_stage` relL2 0.0**（group 4/16/64/256、K=5376 21 groups）。**B70 ONE tiny-shape parity gate（`p78_gate_bf16fc1`；env 同 p77 gate + `P10_FUSED_FC1_F32` unset；P11_ATTN_MICRO=0；timeout 300 s INT+45 s grace；單 process/queue/handle；monitor/gate）：rc=0、wall 10.82 s、GATE PASS（resets 0→0 / oops 0→0 / oom 0→0 / zombies 0→0 / healthy 3→3）**；stderr `[p10][fused-config] f32_fc1_output=0 (P10_FUSED_FC1_F32=0; Option A default bf16 fc1)` → **Option A 實際生效**；**parity gate：KV FAIL（k relL2 3.451051e-03、maxabs 6.25e-02、mismatch 300,539；v relL2 2.069456e-04 PASS 不變、pad_mismatch 0）、MLP delta PASS（6.300955e-04，maxabs 1.0、mismatch 22,976）**；fail-closed 生效（x49）。**與 p77 對比：k 3.242595e-03 → 3.451051e-03（稍差，仍 FAIL）、v 不變 PASS、delta 6.133860e-03 → 6.300955e-04（PASS，改善 9.7×）**。**依規則：tiny gate 仍 FAIL（KV k）→ 立即停手，冇 1-step、冇 8-step、冇 R=8192、冇 retry；本階段 GPU runs = 1 個 tiny gate only；0 事故；B70 收尾健康（resets 0→0、oops 0、zombies 0、healthy 3、GPU idle 228 MiB、avail 29,162 MiB、uptime 10:04）。**

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 272）** | (1) 從 `/tmp/xuan-xpu-p77` copy 到 `/tmp/xuan-xpu-p78`，唯讀讀 bot-2 Phase 78 交付，把 inner m loop（6/7 ConvRot 站點）、bf16_round RoPE/value、f32_fc1_output **Option A（bf16 fc1）** reconcile 到 p77 tree（保留 p77 radix-4 reconcile、p76 integration/p10_long_dit fused toggles、p73 warm、p69 cap、p71 WG-parallel/warm-up/fast epilogue/compact；default-off bit-identical；fail-closed/event/WI/SLM/device pointer/workspace 安全）；記錄 patch；CPU host parity 驗證 radix4 vs ESIMD 0；icpx build libp10dit.so rc=0/0 error；(2) B70 tiny-shape parity gate（新 tag；`P10_USE_FUSED_KV=1 P10_USE_FUSED_MLP=1 P10_FUSED_PARITY_GATE=1` + p73 warm env；P11_ATTN_MICRO=0；確保 Option A bf16 fc1 實際生效）；如 PASS：一次 1-step res_multistep cell；(3) 文件/交接（`XPU_PORT_PHASE78.md`、`xpu/phase78/patches/`、`samples/p78_fused_bf16/`）；不 commit。 |
| **bot-2 交付（唯讀）** | `/home/node/.orca/bots/bot-2/xpu-dit-perf-opt.tar.gz`（52,856 B）、`src/dit_perf_opt.cpp` md5 `cf5ff4e502af990c65a214dc55f04da4`（118,349 B，2,348 lines）、`include/dit_perf_opt.hpp` `7cf6d54563a26d760bd9f3db39ac17d6`、`PHASE78-NOTES.md`。**Lineage 確認：pre-p77**（基於 p73 orig；冇 p76/p77 的 p71 WG-parallel `p71_butterfly_wg`、P68 fast epilogue/compact、P69 SLM cap、P68_OPT_WARMUP/P71_OPT_PAR、p77 radix-4 reconcile、p76 integration）→ **唔可以整包覆蓋**（會丟失 p77 功能）；只 port 三個語意改動。 |
| **reconcile（p78 tree）** | `cp -a /tmp/xuan-xpu-p77 /tmp/xuan-xpu-p78`（p77/p76/p75 未改；`runs/p77_*`、`out/smoke_p77_*` 清空）；`src_p78/dit_perf_opt_p78.cpp` = p77 built（`6bbb284b…`）→ **`e48882cfeb96490f3133ee6c75900805`**（patch `p78_dit_perf_opt_reconcile.patch`，379 行，11 hunks）：(a) **`bf16_round(float)` helper**（`bits=(bits+0x8000u)&0xFFFF0000u`，f32→bf16 round-half-up）；(b) **host `radix4_convrot_f32` + 7 個 device lane-0 scalar ConvRot loop 補回內層 `m` loop**（`nquads=(gn/(4*stride))*stride; b=(q/stride)*4*stride; m=q%stride; i0=b+m`）→ 與 ESIMD `radix4_stage` 的 `select<Stride,1>` 等價（p77 的 `p71_butterfly_wg` 在 P71_OPT_PAR=1 gate 已是 exact；p77 的 7 個 lane-0 站點仍是舊 scalar 形式）；(c) **serial + parallel（P71_OPT_PAR=1）QK RMSNorm+RoPE kernel**：norm output / cos / sin / `x*c` product / **rope output（store 前）** / V pre-scale 全部用 `bf16_round`（p77 的 pending `rope_bf16out` candidate 一併 fold 入）；`p10_long_dit.cpp`（`34ba5c93…` → **`ba2b101d7614619321917a1f587141fa`**，patch `p78_p10_long_dit_optionA_fc1.patch`，47 行）：fused config 的 `c.f32_fc1_output` 改由 env `P10_FUSED_FC1_F32` 控制，**default（unset/0）= false → bf16 fc1 output（= dense fc1 dtype）**，`=1` 回舊 p67 f32 fc1；stderr 加一行 `[p10][fused-config]`。`dit_perf_opt.hpp` e50d9d3d…、`p11_attn_micro.*`、`xpu_i8_gemm.cpp` 全部未改；dense validated path / fused toggles default-off 未改。 |
| **CPU parity（無 GPU）** | `samples/p78_fused_bf16/logs/cpu_parity_check.txt`：**scalar radix-4 WITH inner m loop == ESIMD `radix4_stage` relL2 0.000000e+00 / maxabs 0.0**（group 4/16/64/256；K=5376 21 groups = 0.0）→ bot-2 inner-m port **exact**；p77 的缺失已補齊（p77 cpu_parity：bot-2 scalar（缺 inner m）relL2 0.981）。 |
| **build（`p78_build_p10.sh`，B70）** | `icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p10_long_dit.cpp src/dit_perf_opt.cpp src/p11_attn_micro.cpp -o build/libp10dit.so -I $DNNL_INC -L $DNNL_LIB -ldnnl -Wl,-rpath,$DNNL_LIB -ldl` → **rc=0、0 errors、4 warnings（p75 原有 2 種 ×2：`'main' macro redefined`（p6_dit.cpp:47）、`self-comparison always evaluates to true`（p10_long_dit.cpp:692））**；**libp10dit.so md5 `c3303bcaaf765e2c227e53c16e79d412`**（2,083,704 B）；`nm -D` xpu_i8_gemm symbols=2、p10 api symbols=3、ldd dnnl=1；**p77 lib `e2da218a…` 保留為 `build/libp10dit_p77.so.bak`**；`libp10dit_p76.so.bak` dfe4d065…、`libp10dit_p75.so.bak` 150c75a4… 未動；`libp10dit_dbg.so` dec6a994… 未動。 |
| **tiny-shape parity gate（`p78_gate_bf16fc1`；第 1 個也是唯一的 GPU run）** | 新 tag、新 runner `p78_run_gate.sh`（R=/tmp/xuan-xpu-p78；env snapshot 加一行 `P10_FUSED_FC1_F32`）、單 process/queue/handle、env：`P11_ATTN_MICRO=0 P10_USE_FUSED_KV=1 P10_USE_FUSED_MLP=1 P10_FUSED_PARITY_GATE=1 P68_OPT_FAST=1 P68_OPT_TILE=1 P71_OPT_PAR=1 P68_OPT_WARMUP=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072`（P10_FUSED_FC1_F32 unset → 0）、`p74_smoke.py build/libp10dit.so out/smoke_p78_bf16fc1 128 0`、timeout 300 s INT+45 s grace。**rc=0、wall 10.82 s、GATE PASS（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3）**。**Option A 實際生效**：`[p10][fused-config] f32_fc1_output=0 (P10_FUSED_FC1_F32=0; Option A default bf16 fc1)`。**parity gate：**`[p10][fused-kv-gate] FAIL k_relL2=3.451051e-03 k_maxabs=6.250000e-02 k_mismatch=300539 k_nonfinite=0/0 v_relL2=2.069456e-04 v_maxabs=3.906250e-03 v_mismatch=4394 v_nonfinite=0/0 pad_mismatch=0 n=917504`；`[p10][fused-mlp-gate] PASS delta_relL2=6.300955e-04 delta_maxabs=1.000000e+00 mismatch=22976 n=688128 nonfinite fused=0 dense=0`；`[p10] fused KV/MLP disabled for this process after a parity failure` x49 → **fail-closed 生效**。forward rc=0、wall 0.71 ms、ms [710.4, 2.2, 7.9, 358.7, 308.5]、finite True/True、absmax vo 1.8648546934127808 / ao 0.912539541721344。monitor：VRAM peak 20,833 MiB、host avail min 28,724 MiB、power peak 130 W、core 45 °C / mem 46 °C、util peak 65%。 |
| **與 p77 對比** | p77（6bbb284b）：k 3.242595e-03（maxabs 0.046875、mismatch 530,614）、v 2.069456e-04、delta 6.133860e-03。p78（e48882cf）：**k 3.451051e-03（maxabs 0.0625、mismatch 300,539 → 稍差，FAIL）**、**v 2.069456e-04（不變，PASS）**、**delta 6.300955e-04（PASS，改善 9.7×）**。**
| **fused-on 1-step cell** | **冇做**（tiny gate FAIL on KV k → 依規則立即停手、不 retry、唔跑 1-step、唔跑 8-step、唔跑 R=8192）。因此 **冇** fused-on forward timing（attn/kv/mlp/other）、**冇** fused-on latents vs old anchor（sha256/relL2/cos）、**冇** fused-on VRAM/host/power/temp。對照基準（p75/p76 記錄）：old 26,069.7 ms/step、micro3 25,068.9 ms/step、p76 default-off 1-step forward 26,083.7 ms（anchor `final_latents.pt` sha256 `be08db94…`）。 |
| **停手 / 事故** | **0 事故**：1 個 GPU run（1 個 tiny gate）rc=0、GATE PASS；冇 segfault / timeout / reset 0→1 / Oops / OOM / SSH hang / zombie；**0 retry**；單 process/queue/handle；owner healthy 3 全程；**冇 1-step、冇 8-step、冇 R=8192**。 |
| **決議 / 推薦** | **保持 `P10_USE_FUSED_KV`/`P10_USE_FUSED_MLP` default 0（未改；fused 未 validated）；`libp10dit.so` = `c3303bca…`（p78 tree）的 default-off 路徑一字未改（p10 integration 只加 env toggle 讀取，default 0 = bf16 fc1；dense path 未改）→ 可安全照用。**fused-on 仍被 parity gate 擋住（KV k 3.45e-3），但 **MLP delta 已由 Option A 修好（6.30e-4 PASS）** → 下一步只需解 KV k（見 §4/§5）。** |
| **health（收尾 22:58:35 CST）** | resets **0→0**、Oops 0→0、OOM 0→0、zombies 0→0、healthy **3→3**；GPU idle 228 MiB、temp 41 °C；host avail **29,162 MiB**；uptime 10:04（連續、冇 reboot）；leftover p11 python=0；`xpu-smi ps` No data；`/tmp/xuan-xpu-p78`、`/tmp/xuan-xpu-p77`、`/tmp/xuan-xpu-p76`、`/tmp/xuan-xpu-p75` 全部保留。 |

---

## 1. 背景 / 本階段目標（item 272）

- Phase 77（`XPU_PORT_PHASE77.md`）：radix-4 ConvRot reconcile 後 tiny gate：k relL2 **3.242595e-03**（FAIL ≤3e-3）、v **2.069456e-04** PASS、MLP delta **6.133860e-03**（FAIL）；resets 0→0、healthy 3、fail-closed 生效；冇 1-step；發現 bot-2 scalar radix-4 缺內層 m loop（CPU relL2 0.981 vs ESIMD）。
- 外鄉人（bot-2）Phase 78 修正交付（唯讀；`/home/node/.orca/bots/bot-2/xpu-dit-perf-opt.tar.gz`、`PHASE78-NOTES.md`；靜態/Python CPU 驗證、未 B70）：
  * **ConvRadix-4 內層 m loop**：6 個/7 個 ConvRot 位置補回內層 m loop（host `radix4_convrot_f32`、prologue、MLP SwiGLU、regular epilogue、fast epilogue bf16/f32in）；CPU radix4 vs ESIMD = 0.00e+00（group 4/16/64/256、K5376）。
  * **bf16_round + RoPE kernel**（serial/parallel）：RMSNorm output、cos/sin、`x*c`、`p0+x1*(-sn)`、V 全部 bf16_round 對齊 p10 phase-13d vendor-matching；預期 k ~1.5e-3 PASS、v 不變。
  * **MLP delta 6.13e-3 根因** = `f32_fc1_output=true` vs dense `xpu_i8_gemm_bf16`（fc1 bf16 intermediate）；options A（`f32_fc1_output=false`，與 dense 一致）、B 改 reference、C known limitation。**本階段用 Option A 測試 p10 parity gate**（f32_fc1_output=false / bf16 fc1 output）。
- 目標：(1) reconcile/port 到 p77 tree（保留 p77/p76 全部功能、default-off bit-identical、fail-closed/event/WI/SLM/device pointer/workspace 安全）+ CPU host parity + compile/preflight；(2) tiny-shape parity gate（新 tag；env 同上；P11_ATTN_MICRO=0；timeout ≤300 s INT+45 s grace；單 process/queue/handle；monitor/gate）；如 PASS：一次 1-step res_multistep cell（1344×768/124f/S=37740/seed4242/--stage dit/P10_VSCALE=2^-12；fused KV+MLP on；P11_ATTN_MICRO=0；timeout 300–600 s INT+45 s grace；monitor/gate）；最多兩個 short runs（tiny gate + 1-step）；(3) 文件/交接；不 commit。
- 安全規則（不變）：B70 開機、GPU idle、owner healthy；保持開機；單 process/queue/handle；timeout（tiny 300 s + 45 s drain grace）；VRAM<28 GiB；host RAM 31 GB headroom；模型/owner 唯讀；不改 owner/系統/容器；**任何 kernel launch ≤98,304 WI；SLM≤131,072 B**；任何 compile/preflight fail、launch error、NaN、parity fail、segfault/timeout/reset(0→1)/Oops/SSH hang 立即停手、不 retry、保存 partial。
- **Coordinator 指示**：本階段用 Option A 測試 p10 parity gate（f32_fc1_output=false / bf16 fc1 output；如 module 有 toggle/env，set 為 bf16 fc1；如需要 runtime 修改，記錄；保持 fused toggles default off、validated dense path 不改）；如 Option A 令 fused module 的 mini host ref parity 變差（host ref 仍 f32），清楚分離「p10 dense gate」與「mini host ref」差異並在報告說明（不改 p10 dense reference）；如 MLP delta 仍 >3e-3，記錄實際數字/原因、停手；如 KV fail 或 gate fail/timeout/segfault/reset(0→1)/Oops/SSH hang 立即停手、不 retry、不跑 1-step。

---

## 2. Reconcile（p78 tree、source、build）

### 2.1 p78 tree 與來源

- `cp -a /tmp/xuan-xpu-p77 /tmp/xuan-xpu-p78`；`rm -rf /tmp/xuan-xpu-p78/runs/p77_* /tmp/xuan-xpu-p78/out/smoke_p77_*`；保留 p77/p76/p75 tree（未改）。
- `src_p78/`：`dit_perf_opt_p77.cpp`（= p77 built 6bbb284b…，留作 diff base）、`dit_perf_opt_p78.cpp`（reconciled，e48882cf…）、`p10_long_dit_p77.cpp`（= p76 34ba5c93…，留作 diff base）、`p10_long_dit_p78.cpp`（ba2b101d…）；`p78_build_p10.sh`、`p78_run_gate.sh`。
- 新 source md5（B70 `/tmp/xuan-xpu-p78/src/`）：`dit_perf_opt.cpp` **e48882cfeb96490f3133ee6c75900805**；`p10_long_dit.cpp` **ba2b101d7614619321917a1f587141fa**；`dit_perf_opt.hpp` **e50d9d3d9b5d97cb3b5848506920c46f**（= p77，未改）；`p11_attn_micro.cpp` f75886aa…、`p11_attn_micro.hpp` a3bd3f3c…、`xpu_i8_gemm.cpp` 6bbea47f…、`p6_dit.cpp` 142ddee6…、`p5_dit_run.cpp` 09ac0f53…、`fused_prologue_esimd.cpp` 全部同 p77/p76（未改）。
- 未覆蓋 bot-2 的 `dit_perf_opt.hpp`（7cf6d545…）、`dit_perf_opt.cpp`（cf5ff4e5…）；只 port 三個語意改動 + 保留 p77/p76 tree 的所有功能。
- **沒有 commit**；bot-2/NIMNIM 原檔未改（唯讀）。

### 2.2 ConvRot 內層 m loop：reconcile 對照（p77 → p78）

| 位置 | p77 | p78 |
|---|---|---|
| H host `radix4_convrot_f32` (~line 641) | radix-4 H4^d，**無** inner m loop（只 touch 每 4*stride block 的 1 個元素） | 加 **`nquads=(gn/(4*stride))*stride; for q: b=(q/stride)*4*stride; m=q%stride; i0=b+m`** → `seg[i0+0*stride]=a+b+c-d` … （`a,bb,c,d` 四點） |
| D1 `launch_fused_prologue_tile`（p67 full）lane-0 分支 | 同上無 inner m | 同上加 inner m（`gbuf[i0+...]`） |
| D2 `launch_fused_mlp_swiglu_tile` | 同上 | 同上 |
| D3 `launch_fused_mlp_epilogue_tile_impl`（regular epilogue） | 同上 | 同上 |
| D4 `launch_fused_mlp_epilogue_tile_compact_impl`（P68_OPT_TILE compact epilogue） | 同上 | 同上 |
| D5 `launch_fused_prologue_tile_compact`（P68_OPT_TILE compact prologue；**兩個 pass**：pass2+3、pass4） | 同上無 inner m | 同上，**兩個 pass 都加 inner m** |
| D6 `launch_fused_mlp_epilogue_tile_fast_impl`（P68_OPT_FAST fast epilogue f32in/bf16in） | 同上 | 同上 |
| `p71_butterfly_wg`（P71_OPT_PAR=1 的 WG-parallel 路徑） | **p77 已係 radix-4 WITH inner m loop（exact）** | 未改（已 exact） |

- CPU parity（`cpu_parity_p78.py`，純 Python）：scalar radix-4 **with inner m** vs ESIMD `radix4_stage`：group=4/16/64/256 → relL2 0.000000e+00、maxabs 0.000e+00；K=5376（21 groups）→ 0.000000e+00/0.000e+00。**exact**。
- 注意：P71_OPT_PAR=1 的 gate env 走 `p71_butterfly_wg`（p77 已 exact），所以這 7 個 lane-0 站點的修正對本次 gate 數字無直接影響（是 default-off / serial 路徑的安全性與正確性修復，並讓 host `ref_kv_projection`/`ref_mlp_swiglu` 的 parity oracle 變 exact）。

### 2.3 bf16_round（RoPE/V）reconcile 對照（p77 → p78）

- **`bf16_round(float v)` helper**：`uint32_t bits; memcpy(&bits,&v,4); bits=(bits+0x00008000u)&0xFFFF0000u; memcpy(&result,&bits,4); return result;` — f32→bf16 **round-half-up**（bot-2 PHASE78 2.2）。放在 anon namespace 的 `fail()` 之後（`dit_perf_opt.cpp` ~line 216）。
- **serial path（P71_OPT_PAR=0 時；亦有 ref 對齊）**：`qv = bf16_round(qrow[d]*q_inv*(float)qn[d])`、`kv = bf16_round(...)`；`c/sn = bf16_round(cos/sin)`；`q1/k1 = bf16_round(...)`；`qp0/kp0/qp1/kp1 = bf16_round(qv*c ...)`；**output**：`qo = bf16_round(qp0 + q1*(-sn))`、`ko`、`qo2 = bf16_round(qp1 + qv*sn)`、`ko2`（store 前多一次 bf16 rounding → 對齊 dense 的 bf16 qkv→gather f16）；`v_out = (__hip_half)bf16_round(vrow[d]*vscale)`。
- **parallel path（P71_OPT_PAR=1；本次 gate 實際走的路徑）**：與 serial 相同替換（`bf16_round` 取代原 p77 的 `(float)(T)` 轉型；`qv0/kv0/q1/k1/c/sn/qp*/kp*` 及 output `bf16_round(...)`）。
- 對比 p77：p77 的 parallel/serial 已有 `(float)(T)` bf16 轉型（RNE）於 intermediate，但**冇** output bf16 rounding；p78 換成 `bf16_round`（half-up）且**加了 output bf16 rounding**（= p77 的 pending `rope_bf16out` candidate）。
- `bf16_round` 與 dense 的 `(bf16)` SYCL 轉型差異：dense 是 **RNE**（round-to-nearest-even），`bf16_round` 是 half-up（對 tie 邊界一律往上/遠離零）。CPU 模擬（純 Python；`sim_rope`）：RNE everywhere + output rounding **== dense 0.0**；p78 half-up 版本 ~**4.4e-4**；p77 版本（RNE intermediate、冇 output rounding）~**1.47e-3**；half-up 只在 products 上偏 ~3e-4 relL2（tie 率 ∝ bf16×bf16 產品 ~0.7%），單獨不能解釋 k 變差。

### 2.4 Option A（`f32_fc1_output=false` / bf16 fc1）reconcile 對照

- p10 integration `p10_long_dit.cpp`（`34ba5c93…` → `ba2b101d…`）的 `fcfg` builder：原 `c.f32_fc1_output = true;`（p67/p73 validated settings）→ 改為 `const bool fused_fc1_f32 = getenv("P10_FUSED_FC1_F32") != 0; c.f32_fc1_output = fused_fc1_f32;`（**default unset/0 → false = bf16 fc1 output**，與 dense `p10_dense_mlp_pass` 的 `xpu_i8_gemm_bf16` fc1 一致）；`=1` 回舊 p67 f32 fc1（A/B 用）。加 `[p10][fused-config] f32_fc1_output=%d (...)` stderr 一行（本次 gate 記錄為 0 → **Option A 實際生效**）。
- 效果（p10 dense gate，非 mini host ref）：fused MLP wrapper 走 `fc1_f32=false` 分支 → `xpu_i8_gemm_bf16`（fc1 bf16 output）+ bf16in epilogue（`launch_fused_mlp_epilogue_tile_fast_bf16in`，P68_OPT_FAST=1）→ **delta relL2 6.133860e-03 → 6.300955e-04 PASS**（改善 9.7×）。
- **p10 dense gate vs mini host ref 分離說明**：mini host ref（`ref_mlp_swiglu`，harness 用）仍用 f32 中間（其 fc1 GEMM 是 `gemm_i8_reference` → f32），**未改**；p10 dense gate reference 是 `p10_dense_mlp_pass`（`xpu_i8_gemm_bf16` → bf16 fc1）→ 二者本來就不同精度。Option A 係對齊 **p10 dense**（gate 的比較對象）；mini host ref 的 parity 差異是預期的（f32 fc1 vs bf16 fc1 的 dtype 不一致），不改 p10 dense reference（依指示）。`p10_long_dit.cpp` 的 dense validated path / fused toggles default-off 未改；`dit_perf_opt.hpp`、`p11_attn_micro.*`、`xpu_i8_gemm.cpp` 未改。
- fail-closed / event / WI / SLM / device pointer / workspace：`bf16_round` 只是算術 helper（無新 buffer）；Option A 只係 config bool（p10 只在 fused MLP wrapper 內走 bf16in 分支；`d_fc1`（bf16）與 `d_fc1_f32` 的 scratch 差別由原有 `fc1_f32 ? ... : ...` 處理）；launch caps / SLM / pointer / workspace 不變（wrapper 的 tile plan 在 bf16in 時與 f32in 相同 SLM：fast epilogue 只有 groupbuf[g] f32 = g*4 = 1,024 B/WG；rt 由 prologue 決定；≤98,304 WI / ≤131,072 B 不變）。

### 2.5 build（B70 `/tmp/xuan-xpu-p78`）

- `p78_build_p10.sh`：`icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p10_long_dit.cpp src/dit_perf_opt.cpp src/p11_attn_micro.cpp -o build/libp10dit.so -I $DNNL_INC -L $DNNL_LIB -ldnnl -Wl,-rpath,$DNNL_LIB -ldl` → **rc=0、0 errors、4 warnings（p75 原有 2 種 ×2：`'main' macro redefined`（p6_dit.cpp:47）、`self-comparison always evaluates to true`（p10_long_dit.cpp:692））**；lib md5 **`c3303bcaaf765e2c227e53c16e79d412`**（2,083,704 B）；xpu_i8_gemm symbols=2、p10 api symbols=3、ldd dnnl=1。
- **lib 錄**：p78 `c3303bca…` / p77 `e2da218a…`（`build/libp10dit_p77.so.bak`）/ p76 `dfe4d065…`（`libp10dit_p76.so.bak`）/ p75 `150c75a4…`（`libp10dit_p75.so.bak`）/ dbg `dec6a994…`（`libp10dit_dbg.so`，未動）/ p6 `667d4b38…`（`libp6dit.so`）。
- 沒有 ASan build（p77 tree 沒有獨立 ASan 目標；`libp10dit.so` 是 shared lib；本階段只做 icpx build + CPU parity；未做 ASan preflight）。

---

## 3. 短 gated runs / smoke 結果

### 3.1 為何用 `p78_run_gate.sh`

`p77_run_gate.sh` 的同一 gate/monitor 機制（R=/tmp/xuan-xpu-p78；single process/queue/handle；timeout INT+45 s grace；baseline clean check（resets/oops/oom/zombies 必須 0）；2 s xpu-smi sampler + host MemAvailable sampler；before/after gate；FAIL 即 exit 1、唔 retry）；env snapshot 加一行 `P10_FUSED_FC1_F32` 記錄；smoke 用 `p74_smoke.py build/libp10dit.so out/smoke_p78_bf16fc1 128 0`（S=128、chunk 0 → R=128、rt=32、P71_OPT_PAR=1）。

### 3.2 `p78_gate_bf16fc1`（22:46 CST；**第 1 個也是唯一的 tiny gate**；lib `c3303bca…`）

- env（同 p77 gate + P10_FUSED_FC1_F32 unset）：`P11_ATTN_MICRO=0 P10_USE_FUSED_KV=1 P10_USE_FUSED_MLP=1 P10_FUSED_PARITY_GATE=1 P68_OPT_FAST=1 P68_OPT_TILE=1 P71_OPT_PAR=1 P68_OPT_WARMUP=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072`。
- **rc=0、wall 10.821 s、GATE PASS（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3）**；`[p10][fused-config] f32_fc1_output=0 (P10_FUSED_FC1_F32=0; Option A default bf16 fc1)` → **Option A bf16 fc1 實際生效**。
- **parity gate（FAIL）**：
  - `[p10][fused-kv-gate] FAIL k_relL2=3.451051e-03 k_maxabs=6.250000e-02 k_mismatch=300539 k_nonfinite=0/0 v_relL2=2.069456e-04 v_maxabs=3.906250e-03 v_mismatch=4394 v_nonfinite=0/0 pad_mismatch=0 n=917504`
  - `[p10][fused-mlp-gate] PASS delta_relL2=6.300955e-04 delta_maxabs=1.000000e+00 mismatch=22976 n=688128 nonfinite fused=0 dense=0`
  - fail-closed：`[p10] fused KV/MLP disabled for this process after a parity failure` x49（dense re-materialise、剩餘 block 走 dense）
- forward：rc=0、wall 0.71 ms、ms [710.4, 2.2, 7.9, 358.7, 308.5]、finite True/True、absmax vo 1.8648546934127808 / ao 0.912539541721344（同 p74_smoke 格式；非 timing cell）。
- monitor（`mon_summary.json`）：raw samples 6；VRAM peak **20,833 MiB**（<28 GiB）、host avail min **28,724 MiB**、power peak **130 W**（avg 91.2）、core 45 °C / mem 46 °C、util peak 65%（avg 31.7）。
- CPU parity（同 lib）：`samples/p78_fused_bf16/logs/cpu_parity_check.txt`：scalar radix-4 with inner m == ESIMD radix4_stage 0.0（group 4/16/64/256；K=5376 21 groups = 0.0）。

### 3.3 與 Phase 74/75/76/77 對照

| 項目 | p76 fused-on（radix-2） | p77 fused-on（radix-4） | **p78 fused-on（radix-4 inner-m + bf16_round + Option A bf16 fc1）** |
|---|---|---|---|
| KV k relL2 | 1.396299 | 3.242595e-03 | **3.451051e-03（FAIL；稍差）** |
| KV k maxabs / mismatch | — | 4.6875e-02 / 530,614 | **6.25e-02 / 300,539**（mismatch 減半，maxabs 升） |
| KV v relL2 | 1.307753 | 2.069456e-04 | **2.069456e-04（不變 PASS）** |
| MLP delta relL2 | 1.562035 | 6.133860e-03 | **6.300955e-04（PASS，Option A 生效）** |
| gate | FAIL | FAIL | **FAIL（KV k only）** |
| failing 項目 | 全部 | k + delta | **k only** |
| 1-step fused-on | 冇（gate fail） | 冇（gate fail） | **冇（gate fail；依規則停手）** |
| GPU runs 本階段 | 1 | 2（1 正常 + 1 coordinator 允許） | **1** |

- 對照基準（p75/p76 記錄，本階段**冇做** fused-on timing/parity）：old 26,069.7 ms/step、micro3 25,068.9 ms/step、p76 default-off 1-step forward 26,083.7 ms、anchor `final_latents.pt` sha256 `be08db94…`（p74 old_step1）。

### 3.4 事故 / 停止情況

- **0 事故**：1 個 GPU run（`p78_gate_bf16fc1`）rc=0、GATE PASS；冇 segfault / timeout / reset 0→1 / Oops / OOM / SSH hang / zombie；**0 retry**；單 process/queue/handle；owner healthy 3 全程。
- **依規則停手**：tiny gate FAIL on KV k（3.451e-03 > 3e-3）→ 立即停手：**冇 1-step、冇 8-step、冇 R=8192、冇 retry**；保存 partial（samples/p78_fused_bf16、patches、logs）。
- 收尾健康檢查（22:58:35 CST）：resets 0→0、Oops 0、OOM 0、zombies 0、healthy 3、GPU idle 228 MiB、temp 41 °C、host avail 29,162 MiB、uptime 10:04、leftover p11 python=0、xpu-smi ps No data；`/tmp/xuan-xpu-p78`（+p77/p76/p75）保留。

---

## 4. 解釋與限制

1. **Option A（bf16 fc1）成功**：fused MLP delta 6.133860e-03 → 6.300955e-04（PASS，改善 9.7×）→ 印證 Phase 77 的 MLP delta 根因係 `f32_fc1_output=true` vs dense `xpu_i8_gemm_bf16` 的 fc1 dtype 不一致（不是 ConvRot/RoPE）。`P10_FUSED_FC1_F32` default 0 = bf16 fc1（對齊 p10 dense）；`=1` 回舊 p67 f32 fc1（未跑 A/B）。
2. **KV k 仍 FAIL（3.451051e-03，p77 為 3.242595e-03，稍差）**：v 不變 PASS（2.069456e-04，v 鏈只有 ConvRot+quant → ConvRot radix-4 係對的）；所以 k 殘差來自 qkv GEMM 之前的 prologue / rope 算術差異。p78 的 rope 改動（bf16_round half-up + output bf16 rounding）令 k mismatch 530,614 → 300,539（減半）但 maxabs 0.046875 → 0.0625、relL2 3.24e-3 → 3.45e-3（稍差）→ 誤差分布改變，尚不能靜態 localise（需要 device-side dump / IR，本階段冇 GPU 額度，未跑）。
3. **`bf16_round` half-up vs dense RNE**：dense `(bf16)` SYCL cast 是 round-to-nearest-even；bot-2 `bf16_round` 是 round-half-up。CPU 模擬（rope elements）：RNE+output rounding == dense（0.0）；p78 half-up ~4.4e-4；p77（RNE intermediate、冇 output rounding）~1.47e-3。→ half-up 本身唔應該令 k 變差（反而應改善）；實際量到稍差，可能有：device 端 `bf16_round` 與預期不符（編譯/優化？）、或 rope 之外的殘差（prologue rstd double vs float、qkv GEMM 等等）主導、或 output bf16 rounding 與 dense 的 `(bf16)` cast 在 tie 上的差異被放大（maxabs ↑）→ 需 dump 確認。另一觀察：p77 的 rope intermediate edit 當時 gate 數字「逐位相同」，本階段 p78 的 rope edit 有數字變化 → 說明 p78 的改動確實生效（attrs 對齊），p77 的「無效」仍待 device-IR 檢視。
4. **p10 dense gate vs mini host ref**：p10 parity gate 比對 `p10_dense_kv_pass` / `p10_dense_mlp_pass`（dense validated path，fc1 bf16）；mini host ref（`ref_kv_projection`/`ref_mlp_swiglu`，harness）仍是 f32 中間（fc1 用 `gemm_i8_reference` f32）。兩者本來就唔同精度；Option A 係對齊 **p10 dense**（gate reference），未改 p10 dense reference、未改 host ref。mini host ref 的 parity 不會因 Option A 變得 exact（f32 fc1 vs bf16 fc1 是預期的 dtype 差別）。
5. **default-off bit-identical / validated path 未改**：fused toggles（`P10_USE_FUSED_KV`/`P10_USE_FUSED_MLP`）default off；p10 integration 只加 env toggle 讀取（default 0 = bf16 fc1，只在 fused MLP wrapper 內生效；dense path 不變）；`dit_perf_opt.hpp`、`p11_attn_micro.*`、`xpu_i8_gemm.cpp`、`p5_dit_run.cpp`、`p6_dit.cpp`、`fused_prologue_esimd.cpp` 全部未改 → default-off 路徑與 p77/p76/p75 的 source 邏輯相同（但 lib md5 因新增 helper / toggle 讀取而變）。
6. **安全 / 限制**：fail-closed 生效（gate fail → fused disabled 本 process；dense re-materialise）；launch caps（≤98,304 WI）與 SLM（≤131,072 B）不變（bf16_round 只是算術 helper，Option A 只係 config bool）；event/queue 順序、device pointer/workspace layout 不變；VRAM 峰值 20,833 MiB < 28 GiB；host avail min 28,724 MiB（headroom 足）；單 process/queue/handle；冇 1-step/8-step/R=8192。
7. **未做 / 未驗證**：`P10_FUSED_FC1_F32=1`（舊 f32 fc1 A/B）未跑；p78 lib 的 1-step fused-on、8-step、R=8192、closed sidecar、p50c/d/e、av-vd/vae、B18/B19、phase51 patch 未做（gate FAIL）；ASan build/preflight 未做（無 ASan 目標）；device-side dump/IR 檢視未做（冇 GPU 額度）。

---

## 5. 下一步（Phase 79 候選）

**優先（gate 只剩 KV k 未過；MLP 已 PASS via Option A）**：
1. **device-side dump / diag**：在 p78 tree 加 `P10_DUMP_QKVROPE`/`P10_DUMP_ATTN` 或輕量 `P78_DIAG` stderr 統計（不改 gating），dump fused rope 的 q/k/v 輸出 vs dense（`p10_dense_kv_pass`）逐元素比較（k 的 maxabs 6.25e-2 來自哪些 row/head/dim？是 tie 還是背後的 prologue rstd 差異？）→ localise k 3.45e-3 的來源（prologue vs norm vs rope vs output rounding）。
2. **試 RNE 版本**：把 `bf16_round` 換成 RNE（`(float)(T)` 或 `bits += 0x7fff + ((bits>>16)&1)`）並保留 output bf16 rounding（CPU 模擬對 dense = 0.0）→ 新 lib → 一次 tiny gate；預期 k ~1.5e-3 或更低（PASS）。
3. **如仍 >3e-3**：檢查 prologue（compact prologue 的 rstd double vs dense ESIMD float）、cos/sin 表的來源（`w.cosf/w.sinf` 是否已係 f32→bf16 對齊）、qkv GEMM bf16 一致；必要時比較 fused 與 dense 的 intermediate qkv。
4. **gate PASS 後**：一次 1-step fused-on res_multistep cell（1344×768/124f/S=37740/seed4242/--stage dit/P10_VSCALE=2^-12；fused KV+MLP on；P11_ATTN_MICRO=0；timeout 300–600 s INT+45 s grace；單 process/queue/handle；monitor/gate；latents vs old anchor `be08db94…`）、之後 8-step fused A/B vs old（26,069.7 ms/step）/ micro3（25,068.9 ms/step）/ omni、R=8192 end-to-end、closed sidecar、p50c/d/e、av-vd/vae、B18/B19、phase51 patch。
5. 保持 `P10_USE_FUSED_KV`/`P10_USE_FUSED_MLP` default off 直到 gate PASS；Option A（`P10_FUSED_FC1_F32` default 0 = bf16 fc1）保留；fused KV 不可與 `P11_ATTN_MICRO` bit1 同開（fail-closed disable 不變）。

---

## 6. 交付物

- `XPU_PORT_PHASE78.md`（本報告）
- `xpu/phase78/patches/README.md`
- `xpu/phase78/patches/p78_dit_perf_opt_reconcile.patch`（6bbb284b… → e48882cf…；379 行、11 hunks：bf16_round helper + host/7 device inner m loop + serial/parallel RoPE bf16_round）
- `xpu/phase78/patches/p78_p10_long_dit_optionA_fc1.patch`（34ba5c93… → ba2b101d…；47 行：`P10_FUSED_FC1_F32` env toggle，default 0 = bf16 fc1 Option A + `[p10][fused-config]` 行 + 註解更新）
- `xpu/phase78/patches/p78_dit_perf_opt_p76_to_p78_all.patch`（ee7b38f1… → e48882cf…；601 行；p76→p77→p78 累積 diff）
- `xpu/phase78/patches/p78_dit_perf_opt_p77_only.patch`（6bbb284b… → e48882cf…，= p78_dit_perf_opt_reconcile.patch 同內容；可忽略）
- `samples/p78_fused_bf16/p78_summary.json`
- `samples/p78_fused_bf16/logs/`：`build_p10_p78.log`、`cpu_parity_check.txt`、`parity_evidence.txt`、`run_p78_gate_bf16fc1.log`
- `samples/p78_fused_bf16/runs/p78_gate_bf16fc1/`：`env_snapshot.txt`、`gate.log`、`run.log`、`mon.log`、`host_mem.log`、`mon_summary.json`、`rc.txt`、`wall.txt`
- `samples/p78_fused_bf16/smoke/`：`smoke_p78_bf16fc1.vo.npy`、`smoke_p78_bf16fc1.ao.npy`
- `samples/p78_fused_bf16/tree/`：`dit_perf_opt_p78.cpp`、`p10_long_dit_p78.cpp`、`p78_build_p10.sh`、`p78_run_gate.sh`、`cpu_parity_p78.py`
- B70 保留：`/tmp/xuan-xpu-p78`（`src_p78/`、`src/`、`build/`、`logs/`、`runs/p78_gate_bf16fc1/`、`out/`、`p78_build_p10.sh`、`p78_run_gate.sh`）；`/tmp/xuan-xpu-p77`、`/tmp/xuan-xpu-p76`、`/tmp/xuan-xpu-p75` 未改。
- 未 commit；bot-2 原檔未改；未改 owner venv／`~/h3-intel`／系統套件／模型／容器；冇 reboot/poweroff。
