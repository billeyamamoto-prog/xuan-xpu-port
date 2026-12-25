# XPU 第七十七階段：Phase 77 radix-4 ConvRot 修正版 fused KV/MLP tiny-shape parity gate（**reconcile + build PASS；tiny gate 仍 FAIL（但大幅改善：k 1.396→3.24e-3、v 1.308→2.07e-4、MLP delta 1.562→6.13e-3）；額外 rope bf16-intermediate 修改後 gate 數字不變；1-step fused-on 冇做（依規則停手）；0 事故；B70 健康**）

日期：2026-12-25（CST 21:39–22:16；UTC 13:39–14:16）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p77`（由 `/tmp/xuan-xpu-p76` `cp -a` 派生；**保留**）；`/tmp/xuan-xpu-p76`、`/tmp/xuan-xpu-p75` 未改 · bot-2 / NIMNIM 原檔唯讀 · 未改 owner venv／`~/h3-intel`／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit。

環境：B70 Arc Pro B70（256 CU）、oneAPI DPC++ 2026.2.1、oneDNN 2026.1.1、owner venv torch 2.15.0+xpu、xpu-smi 2.2.0、uptime 8:45→9:21（同 12:54 +08 開機，連續）。**pre-build baseline（21:39 CST）resets=0 / Oops=0 / OOM=0 / zombies=0 / healthy=3 / GPU idle 228 MiB / temp 42 °C / host avail 28,860 MiB / leftover=0。**

> **本階段一句話**：唯讀讀 bot-2 的 Phase 77 修正（`xpu-dit-perf-opt.tar.gz`、`PHASE77-NOTES.md`、`handoff-msg_c9717e95f899_reply.md`；pre-p76 lineage、靜態未編譯）後，**只把 radix-4 ConvRot + quant contract 的改動 port/reconcile 到 p76 tree 的 `dit_perf_opt.cpp`**（不覆蓋整包：p76 tree 已有 p71 WG-parallel `p71_butterfly_wg`、P68 fast epilogue/compact、P68_OPT_TILE、P69 SLM cap、P68_OPT_WARMUP、P71_OPT_PAR、p76 的 p10 integration/default-off），將 host `hadamard_convrot_f32`→`radix4_convrot_f32`、7 個 lane-0 ConvRot loop 改 radix-4 H4^d、**p71 WG-parallel helper 亦改 radix-4 並補回內層 `m` loop**、quant `sc=row_max/127; if (sc<1e-30f) sc=1e-30f`（6 device + host）；`icpx -fsycl` 重建 `libp10dit.so` **rc=0 / 0 error / 4 warning（p75 原有的 2 種 ×2）**，lib `93573300…`（p76 `dfe4d065…`）。p10 integration `p10_long_dit.cpp` 34ba5c93…、`dit_perf_opt.hpp` e50d9d3d…、p11_attn_micro、xpu_i8_gemm 全部未改 → default-off 路徑不變。**B70 tiny-shape parity gate（`P77_RADIX4_GATE` env：P10_USE_FUSED_KV=1 P10_USE_FUSED_MLP=1 P10_FUSED_PARITY_GATE=1 + p73 warm env；P11_ATTN_MICRO=0；timeout 300 s INT+45 s grace；單 process/queue/handle；monitor/gate）：rc=0、wall 10.80 s、GATE PASS（resets 0→0 / oops 0→0 / oom 0→0 / zombies 0→0 / healthy 3→3）；但 parity gate FAIL：k relL2 3.242595e-03（maxabs 4.6875e-02、mismatch 530,614；cos 0.999994746）、v relL2 2.069456e-04（maxabs 3.906e-03、mismatch 4,394；cos 0.999999979）、MLP delta relL2 6.133860e-03（maxabs 4.0、mismatch 553,832；cos 0.999981190）、nonfinite 0、pad_mismatch 0 → **fail-closed 生效（dense re-materialise、剩餘 block 走 dense）**。**與 p76 比較：k 1.396→3.24e-3（−430×）、v 1.308→2.07e-4（−6300×）、delta 1.562→6.13e-3（−255×）** → radix-4 ConvRot 係對的（v 只受 ConvRot+quant 影響，已 2e-4）。**剩餘 3.2e-3/6.1e-3 係另一件事（唔係 ConvRot）**：CPU 模擬顯示 fused rope/norm 路線的算術（f32，無 bf16 intermediate）vs dense p13d vendor-matching（norm output bf16、cos/sin bf16、`x*c` bf16、f32 add、f16 out → 再 bf16 qkv→f16 gather）~3.8e-3 relL2，量級吻合。**唯讀診斷 build**（+`P77_DIAG` 只加 stderr 統計、不改 gating；`libp10dit_dbg.so` dec6a994…）並跑過一次同 gate 的診斷（21:49）：k cosine 0.999994746、rms 0.85333/0.85341、worst k rows 3.5e-3 級；v cosine 0.999999979；delta cosine 0.999981190。**Coordinator (B) 允許做一次額外 tiny-gate run 試修 rope**：apply fused rope **bf16-intermediate** arithmetic patch（parallel+serial+host ref）→ build rc=0 lib `e2da218a…` → **新 tag `p77_radix4_rope_gate` 跑一次**：rc=0、wall 10.85 s、GATE PASS、**parity gate 數字與上一次逐位相同**（k 3.242595e-03、v 2.069456e-04、delta 6.133860e-03、mismatch/maxabs 全同）→ 此 rope edit **冇量測效果**（原因待查：device-IR 檢視/實際走的路徑）。依 coordinator 規則 3（tiny gate 仍 FAIL → 停手、保存 partial、唔跑 1-step、唔再 retry）：**fused-on 1-step 冇做、8-step 冇做、R=8192 冇做；本階段 GPU runs = 2 個 tiny gate only（1 個 regular + 1 個 coordinator 允許的 extra）；0 事故、0 retry；B70 收尾健康（resets 0→0、oops 0、zombies 0、healthy 3、GPU idle 228 MiB、avail 29,157 MiB、uptime 9:21）。**

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 262）** | (1) 從 `/tmp/xuan-xpu-p76` copy 到 `/tmp/xuan-xpu-p77`，唯讀讀 bot-2 Phase 77 交付，將 radix-4 ConvRot + quant contract reconcile/port 到 p76 tree 的 fused module（保留 p76 的 p71 warm/WG-parallel/fast epilogue/compact/p69 cap/p71 warm-up/mutex、toggles default off、default-off bit-identical）；記錄 patch、重 build、CPU parity 檢驗；(2) B70 tiny-shape parity gate（新 tag；P10_USE_FUSED_KV=1 P10_USE_FUSED_MLP=1 P10_FUSED_PARITY_GATE=1 + p73 warm env；P11_ATTN_MICRO=0）；如 PASS 且安全許可，一次 1-step fused-on cell；(3) 文件/交接（`XPU_PORT_PHASE77.md`、`xpu/phase77/patches/`、`samples/p77_fused_radix4/`）；不 commit。 |
| **bot-2 交付（唯讀）** | `/home/node/.orca/bots/bot-2/xpu-dit-perf-opt.tar.gz`（51,902 B）、`xpu-dit-perf-opt/src/dit_perf_opt.cpp` md5 `bc5e52efd65638fcc4651cd84ccff639`（113,269 B，2,274 lines）、`include/dit_perf_opt.hpp` `7cf6d54563a26d760bd9f3db39ac17d6`、`PHASE77-NOTES.md`、`handoff-msg_c9717e95f899_reply.md`。**Lineage 確認：pre-p76**（=p73 orig + radix-4 改動；冇 p76 的 p71 WG-parallel `p71_butterfly_wg`、P68 fast epilogue/compact、P69 SLM cap、P68_OPT_WARMUP/P71_OPT_PAR `p71_env_on`、`p68_opt_fast` 等）→ **唔可以整包覆蓋**（會丟失 p76 integration）；只 port radix-4 + quant contract 的語意改動。 |
| **reconcile（p77 tree）** | `cp -a /tmp/xuan-xpu-p76 /tmp/xuan-xpu-p77`（p76/p75 未改；`runs/*`、`out/*` 清空）；`src_p77/dit_perf_opt.cpp` = p76 module（`ee7b38f1…`）→ **radix-4 only `f12af31a…`**（patch `p77_dit_perf_opt_radix4_reconcile.patch`，380 行）：(a) host `hadamard_convrot_f32` → `radix4_convrot_f32`（H4^d：`r0=a+b+c-d`、`r1=a+b-c+d`、`r2=a-b+c+d`、`r3=-a+b+c+d`；stride 1/4/16/64；`1/sqrt(G)`；非 power-of-two group return）；(b) **7 個 device lane-0 ConvRot loop**（`launch_fused_prologue_tile` p67 full、`launch_fused_mlp_swiglu_tile`、`launch_fused_mlp_epilogue_tile_impl`、`launch_fused_mlp_epilogue_tile_compact_impl`、`launch_fused_prologue_tile_compact`（兩個 pass）、`launch_fused_mlp_epilogue_tile_fast_impl`）→ radix-4 形式；(c) **p71 WG-parallel `p71_butterfly_wg`**（P71_OPT_PAR=1 的路徑）亦改 radix-4 H4^d，**並補回 bot-2 漏掉的內層 `m` loop**（見 §2.3；bot-2 scalar 形式 stride>=4 係唔等價 ESIMD）；(d) quant contract：`sc = row_max/127; if (sc < 1e-30f) sc = 1e-30f`（was `(row_max > 0.0f) ? row_max/127.0f : 1.0f`）@ 6 device sites（prologue / MLP SwiGLU / regular epilogue / compact epilogue / fast epilogue f32in / compact prologue）+ host `rowwise_quant_i8`（`mx/127; if (sc<1e-30) sc=1e-30`；was `(mx>0)? mx/127 : 1.0f`）。**`dit_perf_opt.hpp`（e50d9d3d…）、`p10_long_dit.cpp`（34ba5c93…）、`p11_attn_micro.*`、`xpu_i8_gemm.cpp` 全部未改**（no API change；no p10 integration change；default-off 路徑不變）。 |
| **CPU 檢驗（無 GPU）** | `samples/p77_fused_radix4/logs/cpu_parity_check.txt`：**WG-parallel radix-4 helper vs ESIMD `radix4_stage` relL2 0.000000e+00（maxabs 0.0；單 group 256 與 K=5376 → 21 groups 皆 0）** ✓；bot-2 **scalar** radix-4（host `radix4_convrot_f32` + lane-0 serial 7 sites）vs ESIMD relL2 **0.981**（cos 0.200）→ 唔等價（原因：內層 `m` loop 缺失，見 §2.3）；old radix-2 vs ESIMD relL2 1.405（cos 0.013）；H4 sign pattern `[1,2,3,4]` stride=1 → `[2,4,6,8]` ✓。 |
| **build（`p77_build_p10.sh`，B70）** | `icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p10_long_dit.cpp src/dit_perf_opt.cpp src/p11_attn_micro.cpp -o build/libp10dit.so -I $DNNL_INC -L $DNNL_LIB -ldnnl -Wl,-rpath,$DNNL_LIB -ldl` → **rc=0、0 errors、4 warnings（p75 原有 2 種 ×2：`'main' macro redefined`（p6_dit.cpp:47）、`self-comparison always evaluates to true`（p10_long_dit.cpp:675））**；**libp10dit.so md5 `93573300f2820765cd50e451854c55f8`**（2,079,496 B；radix-4 only）；`nm -D` xpu_i8_gemm symbols=2、p10 api symbols=3、ldd dnnl=1；`build/libp10dit_p76.so.bak` = p76 lib（dfe4d065…）、`build/libp10dit_p75.so.bak` 150c75a4…、`build/libp6dit.so` 667d4b38… 未動。**rope bf16-intermediate 版本**：lib `e2da218ac4cc28aa812efa6e6449b69a`（2,083,592 B；rc=0、0 errors、4 warnings）；**pending bf16-output-rounding 版本**：`cbe5c6a2511f9f32211b2219031c7a04`（168,314 B；**未 build、未跑**）。 |
| **tiny-shape parity gate（`p77_radix4_gate`；radix-4 only）** | 新 tag、新 runner `p77_run_gate.sh`（copy p76_run_cell 的 gate/monitor 機制但 R=/tmp/xuan-xpu-p77、cmd 係任意 python script）、單 process/queue/handle、`P77_RADIX4_GATE` env：`P11_ATTN_MICRO=0 P10_USE_FUSED_KV=1 P10_USE_FUSED_MLP=1 P10_FUSED_PARITY_GATE=1 P68_OPT_FAST=1 P68_OPT_TILE=1 P71_OPT_PAR=1 P68_OPT_WARMUP=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072`、`p74_smoke.py build/libp10dit.so out/smoke_p77_radix4 128 0`、timeout 300 s INT+45 s grace。**rc=0、wall 10.80 s、GATE PASS（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3）**；**parity gate FAIL**：`[p10][fused-kv-gate] FAIL k_relL2=3.242595e-03 k_maxabs=4.687500e-02 k_mismatch=530614 k_nonfinite=0/0 v_relL2=2.069456e-04 v_maxabs=3.906250e-03 v_mismatch=4394 v_nonfinite=0/0 pad_mismatch=0 n=917504`；`[p10][fused-mlp-gate] FAIL delta_relL2=6.133860e-03 delta_maxabs=4.000000e+00 mismatch=553832 n=688128 nonfinite fused=0 dense=0`；之後 `[p10] fused KV/MLP disabled for this process after a parity failure`（49 次）→ **fail-closed 生效**。forward rc=0、finite True/True、absmax vo 1.8054637908935547 / ao 0.776713490486145。monitor：VRAM peak 20,783 MiB、host avail min 28,795 MiB、power peak 91 W、core 46 °C / mem 46 °C、util peak 60%。 |
| **與 p76 對比** | p76 fused-on（radix-2）：k 1.396299 / v 1.307753 / delta 1.562035（cos ~0.017）→ p77 radix-4：k **3.242595e-03**（cos 0.999994746）、v **2.069456e-04**（cos 0.999999979）、delta **6.133860e-03**（cos 0.999981190）→ **改善 430× / 6300× / 255×**；仍超過 3e-3 gate（k 1.08×、delta 2.04×）。**v 已 ≪3e-3 → ConvRot radix-4 係正確的**（v 鏈只有 ConvRot+quant）；k/delta 的剩餘差異係另一件事（見 §4）。 |
| **額外 tiny gate（coordinator (B) 允許一次）** | 依 coordinator 指示先靜態改 fused rope_gather/norm kernel 為 dense p13d vendor-matching bf16-intermediate arithmetic（parallel+serial+host ref；見 §2.4）→ build rc=0 lib `e2da218a…` → 新 tag **`p77_radix4_rope_gate`**（同 env、同一 gate build、新 tag；21:55 CST）：rc=0、wall 10.85 s、**GATE PASS**（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3）、**parity gate FAIL，數字與 p77_radix4_gate 逐位相同**（k 3.242595e-03、v 2.069456e-04、delta 6.133860e-03；k_mismatch 530,614 / v_mismatch 4,394 / mismatch 553,832 / maxabs 全同）→ **此 rope edit 冇量測效果**（原因待查，見 §4.4）。monitor：VRAM peak 21,034 MiB、host avail min 28,675 MiB、power peak 143 W、core 47 °C / mem 46 °C、util peak 67%。 |
| **fused-on 1-step cell** | **冇做**（tiny gate 仍 FAIL → 依 coordinator 規則 3 & 安全規則：停手、不 retry、唔跑 1-step、唔跑 8-step、唔跑 R=8192）。因此 **冇** fused-on forward timing（attn/kv/mlp/other）、**冇** fused-on latents vs old anchor（sha256/relL2/cos）、**冇** fused-on VRAM/host/power/temp。對照基準：p75 old 26,069.7 ms/step、micro3 25,068.9 ms/step、p76 default-off 1-step forward 26,083.7 ms（anchor `final_latents.pt` sha256 `be08db94…` = p74 old_step1 byte-identical）。 |
| **停手 / 事故** | **0 事故**：2 個 GPU run（2 個 tiny gate）全部 rc=0、GATE PASS；冇 segfault / timeout / reset 0→1 / Oops / OOM / SSH hang / zombie；**0 retry**；單 process/queue/handle；`xpu-smi ps` No data；owner healthy 3 全程；**冇 1-step、冇 8-step、冇 R=8192**。 |
| **決議 / 推薦** | **保持 `P10_USE_FUSED_KV`/`P10_USE_FUSED_MLP` default 0（未改；fused 未 validated）；`libp10dit.so` = `e2da218a…`（p77 tree；radix-4 + rope bf16-intermediate）的 default-off 路徑一字未改（p10 integration 未動）→ 可安全照用（default off，bit-identical 於 p76/p75/p74 anchor 的 source 邏輯）；**fused-on 仍被 parity gate 擋住（k 3.24e-3、delta 6.13e-3）→ 唔可以開**。下一步 Phase 78：見 §5。 |
| **health（收尾 22:15:48 CST）** | resets **0→0**、Oops 0→0、OOM 0→0、zombies 0→0、healthy **3→3**；GPU idle 228 MiB、temp 42 °C；host avail **29,157 MiB**；uptime 9:21（連續、冇 reboot）；leftover p11 python=0；`xpu-smi ps` No data；`/tmp/xuan-xpu-p77`、`/tmp/xuan-xpu-p76`、`/tmp/xuan-xpu-p75` 全部保留。 |

---

## 1. 背景 / 本階段目標（item 262）

- Phase 76（`XPU_PORT_PHASE76.md`）：fused KV/MLP toggles 已接入 p10（`p10_long_dit.cpp` 34ba5c93…）、`dit_perf_opt.cpp` ee7b38f1…，lib dfe4d065…；default-off bit-identical（smoke + 1-step 對 p74 old_step1 byte-identical）；**fused-on tiny gate FAIL**（KV k 1.396 / v 1.308 / MLP delta 1.562），根因：fused module 用 radix-2 in-place butterfly，p10 validated dense ESIMD prologue 用 **radix-4 Kronecker H4^d**（`fused_prologue_esimd.cpp` `radix4_stage`）→ 非 permutation-equivalent（CPU relL2 1.74、cos 0.049）。冇做 fused-on full run。
- 外鄉人（bot-2）Phase 77 修正交付（`/home/node/.orca/bots/bot-2/xpu-dit-perf-opt.tar.gz`、`PHASE77-NOTES.md`、`handoff-msg_c9717e95f899_reply.md`）：6 個 ConvRot 位置（host `radix4_convrot_f32` + prologue + MLP SwiGLU + regular epilogue + fast epilogue bf16 + fast epilogue f32in）改 radix-4 H4^d（sign pattern `r0=a+b+c-d` / `r1=a+b-c+d` / `r2=a-b+c+d` / `r3=-a+b+c+d`；stride 1/4/16/64；1/sqrt(256)=1/16）；quant contract `sc=row_max/127; if(sc<1e-30f) sc=1e-30f; clamp(rint(v/sc),-127,127)` round-half-even；保留 lane0 serial / fast epilogue SLM ~1KB / GEMM warm-up mutex / RoPE serial default / toggles default false / validated dense / fail-closed；**靜態/Python CPU 驗證、未 B70**。**注意 lineage**：bot-2 模組係 **pre-p76**（基於 p73 orig；冇 p76 tree 的 p71 WG-parallel `p71_butterfly_wg`/`p71_env_on`/P68 fast epilogue/compact/P69 SLM cap/P68_OPT_WARMUP/P68_OPT_TILE）→ 需要 reconcile/port，唔可以盲目覆蓋（會丟失 p76 integration/default-off bit-identical）。
- 本階段目標：(1) reconcile/port radix-4 + quant contract 到 p76 tree 的 fused module + compile/preflight；(2) tiny-shape parity gate（新 tag；`P10_USE_FUSED_KV=1 P10_USE_FUSED_MLP=1 P10_FUSED_PARITY_GATE=1` + p73 warm env；`P11_ATTN_MICRO=0`；timeout ≤300 s INT+45 s grace；單 process/queue/handle；monitor/gate；KV q/k/v + MLP delta ≤3e-3）；如 PASS 且安全許可：一次 1-step res_multistep cell（1344×768/124f/S=37740/seed4242/--stage dit/P10_VSCALE=2^-12；fused on + P11_ATTN_MICRO=0；timeout 300–600 s INT+45 s grace；latents vs old anchor）；(3) 文件/交接（`XPU_PORT_PHASE77.md`、`xpu/phase77/patches/`、`samples/p77_fused_radix4/`）；不 commit。
- 安全規則（不變）：B70 開機、GPU idle、owner healthy；保持開機；單 process/queue/handle；timeout（tiny 300 s + 45 s drain grace）；VRAM<28 GiB；host RAM 31 GB headroom；模型/owner 唯讀；不改 owner/系統/容器；**任何 kernel launch ≤98,304 WI；SLM≤131,072 B**；任何 compile/preflight fail、launch error、NaN、parity fail、segfault/timeout/reset(0→1)/Oops/SSH hang 立即停手、不 retry、保存 partial。
- **Coordinator 追加指示（`msg_3c620e5d86d5`）**：選 **(B)** 但有嚴格界線——(1) 允許做**一次**額外 tiny-gate run：先靜態把 fused rope_gather/norm kernel 改成 dense p13d vendor-matching bf16 intermediate arithmetic（檢查 QK RMSNorm/RoPE/gather/vscale/rounding；唔好改 ConvRot/radix-4；保留 radix-4 fix、default-off p10 bit-identical、fail-closed、event/WI≤98,304/SLM≤131,072/device pointer/bounds/workspace）；compile rc=0 + preflight 後只跑一次 tiny parity gate（同一 gate build/env，新 tag）；(2) 如果且只如果 gate PASS（≤3e-3 並全 finite）→ 允許再做**一次** 1-step res_multistep cell（1344×768/124f/S=37740/seed4242/--stage dit/P10_VSCALE=2^-12；fused KV+MLP on；P11_ATTN_MICRO=0；timeout 300–600 s INT+45 s grace；單 process/queue/handle；monitor/gate 完整）；最多總共兩個 extra GPU runs（tiny gate + 1-step）；唔好跑 8-step、唔好跑 R=8192、唔好 retry；(3) 如果 tiny gate 仍然 FAIL（或 timeout/segfault/reset 0→1/Oops/SSH hang）：立即停手、保存 partial results、唔跑 1-step、唔再 retry、寫報告；(4) B70 reset baseline=0、單 process/queue、唔改 owner/系統/容器、不 commit；收尾檢查健康；`/tmp/xuan-xpu-p77` 保留。

---

## 2. Reconcile（p77 tree、source、build）

### 2.1 p77 tree 與來源

- `cp -a /tmp/xuan-xpu-p76 /tmp/xuan-xpu-p77`；`rm -rf /tmp/xuan-xpu-p77/runs/* /tmp/xuan-xpu-p77/out/*`；保留 p76/p75 tree（未改）。
- `src_p77/`：`dit_perf_opt.cpp`（reconciled；見下表）、`dit_perf_opt_p76_pre_radix4.cpp`（= p76 module ee7b38f1…，留作 diff base）、`p10_long_dit.cpp`（= p76 34ba5c93…，未改）、`p10_long_dit_dbg.cpp`（診斷版，183509be…，只加 stderr 統計）；`p77_build_p10.sh`、`p77_run_gate.sh`。
- 新 source md5（B70 `/tmp/xuan-xpu-p77/src/`）：`dit_perf_opt.cpp` **6bbb284b32d54f156cd26f3ae0dbee59**（rope intermediate 版本 = built/run）；**radix-4 only f12af31a06197463d091b22ec4b03446**；**pending bf16-out cbe5c6a2511f9f32211b2219031c7a04**；`p10_long_dit.cpp` **34ba5c93320f36aca67273326d1479c4**（= p76，未改）；`dit_perf_opt.hpp` **e50d9d3d9b5d97cb3b5848506920c46f**（= p76，未改）；p11_attn_micro.cpp f75886aa…、p11_attn_micro.hpp a3bd3f3c…、xpu_i8_gemm.cpp 6bbea47f…、p6_dit.cpp、p5_dit_run.cpp、fused_prologue_esimd.cpp 全部同 p76（未改）。
- 未覆蓋 bot-2 的 `dit_perf_opt.hpp`（7cf6d545…）與 `dit_perf_opt.cpp`（bc5e52ef…）；只 port 語意改動 + 保留 p76 tree 的所有 p71/P68/P69 功能。
- **沒有 commit**；bot-2/NIMNIM 原檔未改（唯讀）。

### 2.2 六個/七個 ConvRot 位置 + quant contract 的 reconcile 對照

| # | 位置（p76 tree `dit_perf_opt.cpp`） | p76（radix-2） | p77 reconcile |
|---|---|---|---|
| H | host `hadamard_convrot_f32` → `radix4_convrot_f32`（line ~641） | `for len=1..gn step*2: a+b, a-b`；`inv_sqrt_g` | **radix-4 H4^d**（stride=1..gn step*4；base step 4*stride；`seg[base+0*stride]=a+b+c-d` … `seg[base+3*stride]=-a+b+c+d`）；`seg = w + g0`；`if ((gn & (gn-1)) != 0) return`；`seg[j] *= inv_sqrt_g` |
| D1 | `launch_fused_prologue_tile`（p67 full；P68_OPT_TILE=0 時） | lane0 radix-2 | lane0 **radix-4**（`for stride ... { for base ... { a=gbuf[base+0*stride] ... } }`） |
| D2 | `launch_fused_mlp_swiglu_tile` | lane0 radix-2 | lane0 **radix-4** |
| D3 | `launch_fused_mlp_epilogue_tile_impl`（regular epilogue，`opt_fast=0/opt_tile=0`） | lane0 radix-2 | lane0 **radix-4** |
| D4 | `launch_fused_mlp_epilogue_tile_compact_impl`（P68_OPT_TILE compact epilogue） | lane0 radix-2 | lane0 **radix-4** |
| D5 | `launch_fused_prologue_tile_compact`（P68_OPT_TILE compact prologue；**兩個 pass：pass2+3 與 pass4 重做**） | lane0 radix-2 | lane0 **radix-4**（兩個 pass 都改） |
| D6 | `launch_fused_mlp_epilogue_tile_fast_impl`（P68_OPT_FAST fast epilogue f32in/bf16in） | lane0 radix-2 | lane0 **radix-4** |
| P71 | `p71_butterfly_wg`（**p76 tree 的 P71_OPT_PAR=1 WG-parallel 路徑**；bot-2 pre-p76 冇此 helper） | radix-2 WG-parallel（`npairs`、`(a+b)/(a-b)`） | **radix-4 WG-parallel with inner m loop**：`nquads=(gn/(4*stride))*stride`、`q` → `b=(q/stride)*(4*stride)`、`m=q-(b/(4*stride))*stride`、`i0=b+m`、`a=gbuf[i0+0*stride]`…`gbuf[i0+3*stride]=-a+bb+c+d`；`group_barrier` 每 stride。**CPU 驗證 = ESIMD radix4_stage 0.0 relL2**。 |
| Q | quant contract（6 device sites + host `rowwise_quant_i8`） | `float sc = (row_max > 0.0f) ? row_max/127.0f : 1.0f;` | **`float sc = row_max / 127.0f; if (sc < 1e-30f) sc = 1e-30f;`**（6 device sites；host `mx`） |

- **未改**：`P10_USE_FUSED_KV`/`P10_USE_FUSED_MLP` toggles（default 0）、`p10_long_dit.cpp`（34ba5c93…）、`dit_perf_opt.hpp`（e50d9d3d…）、`p11_attn_micro.*`、`xpu_i8_gemm.cpp`、所有 launch 參數/WI/SLM 計算（sites 只改 loop body 與 `sc` 兩行；無新增 launch、無改 WI/SLM 上限、無改 event/queue 次序、無改 device pointer/workspace/scratch 大小）。
- patch：`xpu/phase77/patches/p77_dit_perf_opt_radix4_reconcile.patch`（`ee7b38f1…` → `f12af31a…`；380 行；19 hunks：host ref 1、p71 helper 1、7 個 device loop、6 個 sc 行 + host rowwise_quant）。
- **重要 static 發現（CPU 檢驗）**：bot-2 的 **scalar** radix-4 loop（`for base in range(0,gn,4*stride): a=seg[base], b=seg[base+stride], c=seg[base+2*stride], d=seg[base+3*stride]`，**冇內層 `m` loop**）**唔等價** ESIMD `radix4_stage`（ESIMD `select<Stride,1>(base)` 係 `Stride` 個 contiguous 元素 vector：a=v[base..base+Stride-1]、b=v[base+Stride..]...，結果 elementwise 寫回）→ scalar 形式在 stride>=4 只 touch 每一 4*stride block 的 1 個元素、skip 其餘；CPU：scalar vs ESIMD relL2 **0.981**（cos 0.200）、maxabs 2.99；old radix-2 1.405。**p71_butterfly_wg（我改的 WG-parallel，帶內層 `m` loop）才係 exact**（relL2 0.0，maxabs 0.0，單 group 256 與 K=5376 → 21 groups 都 0）。→ **gate env 有 `P71_OPT_PAR=1` → 實際走 WG-parallel helper（正確）→ ConvRot 正確**；bot-2 scalar 形式（host `radix4_convrot_f32` + 7 個 lane-0 serial sites）留待 Phase 78 補內層 `m` loop 再驗（P71_OPT_PAR=0 路徑未用過）。

### 2.3 build（B70 `/tmp/xuan-xpu-p77`）

- `p77_build_p10.sh`：同 p76 build line；source `src_p77/dit_perf_opt.cpp` → `src/dit_perf_opt.cpp`；`src_p76/p10_long_dit.cpp` → `src/p10_long_dit.cpp`；`src/dit_perf_opt.hpp` 不變。
- **radix-4 only build**：`rc=0、0 errors、4 warnings`（p75 原有的 `'main' macro redefined`（p6_dit.cpp:47）同 `self-comparison always evaluates to true`（p10_long_dit.cpp:675），各 ×2）→ **libp10dit.so `93573300f2820765cd50e451854c55f8`**（2,079,496 B）；`nm -D` xpu_i8_gemm symbols 2、p10 api symbols 3、`ldd|grep -ci dnnl`=1；前一個 lib 備份為 `build/libp10dit_p76.so.bak`（dfe4d065…）。
- **rope bf16-intermediate build**：`rc=0、0 errors、4 warnings` → **libp10dit.so `e2da218ac4cc28aa812efa6e6449b69a`**（2,083,592 B；SPIR-V section 0xce360 vs radix-4-only 0xccf90 → device code 有變）。
- **pending bf16-output-rounding**：只寫好 source（`cbe5c6a2…`），**未 build、未跑**（超出 coordinator 允許的一次 extra GPU run）。
- 診斷 build `libp10dit_dbg.so` `dec6a9945063f02f865ad2e70827f9db`（2,087,968 B；radix-4 reconcile + `P77_DIAG` stderr 統計，**不改 gating**；同 gate 跑 1 次，21:49）。
- 未做 ASan build（p76 tree 無 ASan harness；只有 native icpx build）。

### 2.4 rope arithmetic（coordinator (B) 允許的一次 extra 嘗試；靜態改）

- 檔案：`p77_dit_perf_opt_rope_bf16_intermediate.patch`（`f12af31a…` → `6bbb284b…`；176 行）。
- `launch_qk_rmsnorm_rope_gather_tile` 的 **P71 parallel 分支**（`if (p71_opt_par())`）與 **serial fallback** 都改：norm 輸出 bf16（`(float)(T)((qrow[d]*q_inv)*(float)qn[d])`）、cos/sin bf16（`(float)(T)cosf[...]`）、`x*c` bf16（`qp0=(float)(T)(qv0*c)`）、f32 add（`qp0 + q1*(-sn)`）、f16 輸出（同舊）；非 rope dims `(__hip_half)qv0`（無 bf16）；v 不變（`(__hip_half)(vrow[d]*vscale)`）；host `ref_kv_projection` 同款 bf16 次序（`q0v` 保留 pre-rope）。
- **未改**：ConvRot / radix-4 / quant / MLP / SWiGLU / toggles / p10 integration / fail-closed / WI / SLM / event / pointer / workspace。
- **結果（見 §3.3）**：gate 數字與 radix-4-only **逐位相同** → 此 edit **冇量測效果**（原因待查，§4.4）。

---

## 3. 短 gated runs / smoke 結果

### 3.1 為何用 `p77_run_gate.sh`

- 新 runner（`samples/p77_fused_radix4/tree/p77_run_gate.sh`）：copy p76 的 gate/monitor 機制（baseline clean 檢查、2 s xpu-smi sampler、host MemAvailable sampler、env snapshot、before/after gate、rc/wall、單 process/queue/handle、timeout INT + 45 s grace），但 R=/tmp/xuan-xpu-p77 且 `cmd` 為任意 python script（`p74_smoke.py` 或 `p11_run.py`）。
- **沒有**用 p76 runner 直接跑（會寫入 p76 tree；依規則 p76/p75 不改）。
- 所有 runs：timeout 300 s INT + 45 s grace（實際 wall ~10.8 s）、`PYTHONUNBUFFERED=1`、monitor/gate。

### 3.2 `p77_radix4_gate`（radix-4 only；21:42 CST；**第 1 個 tiny gate**）

- 命令：`cd /tmp/xuan-xpu-p77 && P11_ATTN_MICRO=0 P10_USE_FUSED_KV=1 P10_USE_FUSED_MLP=1 P10_FUSED_PARITY_GATE=1 P68_OPT_FAST=1 P68_OPT_TILE=1 P71_OPT_PAR=1 P68_OPT_WARMUP=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 timeout -k 45 --signal=INT 300 bash ./p77_run_gate.sh p77_radix4_gate 300 p74_smoke.py build/libp10dit.so out/smoke_p77_radix4 128 0`
- **GATE: PASS**（rc=0、resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3）；wall 10.80 s；lib `93573300…`；S=128、chunk=0→R=128、rt 32（KV prologue 8192 WI / 65,536 B；MLP prologue 16,384 WI / 131,072 B；P71 rope 57,344 WI；全部 ≤98,304 WI、SLM ≤131,072 B）。
- **parity gate：FAIL**
  - `[p10][fused-kv-gate] FAIL k_relL2=3.242595e-03 k_maxabs=4.687500e-02 k_mismatch=530614 k_nonfinite=0/0 v_relL2=2.069456e-04 v_maxabs=3.906250e-03 v_mismatch=4394 v_nonfinite=0/0 pad_mismatch=0 n=917504`
  - `[p10][fused-mlp-gate] FAIL delta_relL2=6.133860e-03 delta_maxabs=4.000000e+00 mismatch=553832 n=688128 nonfinite fused=0 dense=0`
  - 之後 `[p10] fused KV/MLP disabled for this process after a parity failure`（×49）→ fail-closed：dense re-materialise、剩餘 block 走 dense。
- forward rc=0、finite True/True、absmax vo 1.8054637908935547 / ao 0.776713490486145；`mem MiB [18470.8, 28.9, 18499.8]`（p10 的 ws 同 p76 smoke）。
- monitor（p75_mon_summ）：raw 6；power peak 91 W（avg 84.7）；**VRAM peak 20,783 MiB**（avg 11,395）；core 46 °C / mem 46 °C；util peak 60%（avg 33%）；**host avail min 28,795 MiB**（max 29,155）。
- **與 p76 對比（同 gate env）**：p76 k 1.396299 / v 1.307753 / delta 1.562035（cos ~0.017）→ p77 k **3.242595e-03** / v **2.069456e-04** / delta **6.133860e-03**；k cos 0.999994746、v cos 0.999999979、delta cos 0.999981190（diag build 量）。**改善 430× / 6300× / 255×；v 已 ≪3e-3。**
- 失敗模式：唔係 tolerance 邊界（k 3.24e-3 vs gate 3e-3、delta 6.13e-3 vs 3e-3；cos 0.99998–0.999995 → 係「近似但唔夠近」）；亦唔係 radix-4 錯（v 2e-4 證明 ConvRot 對）。

### 3.3 `p77_radix4_rope_gate`（coordinator (B) 允許的一次 extra tiny gate；21:55 CST）

- 前置：apply rope bf16-intermediate patch（§2.4）→ build rc=0 lib `e2da218a…`（0 errors、4 warnings）。
- 命令：同上但 lib 為 `build/libp10dit.so`（e2da218a）、tag `p77_radix4_rope_gate`、out `out/smoke_p77_rope`（同 env、同 gate runner）。
- **GATE: PASS**（rc=0、resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3）；wall 10.85 s。
- **parity gate：FAIL，數字與 `p77_radix4_gate` 逐位相同**：
  - `k_relL2=3.242595e-03 k_maxabs=4.687500e-02 k_mismatch=530614 ... v_relL2=2.069456e-04 v_maxabs=3.906250e-03 v_mismatch=4394 ... pad_mismatch=0 n=917504`
  - `delta_relL2=6.133860e-03 delta_maxabs=4.000000e+00 mismatch=553832 n=688128 nonfinite fused=0 dense=0`
  - `diff runs/p77_radix4_gate/run.log runs/p77_radix4_rope_gate/run.log` → 只 open/wall timing 一行唔同，gate lines 0 diff。
- monitor：raw 6；power peak 143 W（avg 93.5）；**VRAM peak 21,034 MiB**（avg 11,289）；core 47 °C / mem 46 °C；util peak 67%（avg 35%）；**host avail min 28,675 MiB**（max 28,951）。
- **結論**：rope bf16-intermediate edit **在 gate 上冇量測效果**（數字逐位相同）→ 唔係剩餘 k/delta 差异的來源（或 edit 未進入實際執行的路徑——待查，§4.4）。**依 coordinator 規則 3：停手、唔跑 1-step、唔再 retry。**

### 3.4 診斷 run（`P77_DIAG`；libp10dit_dbg.so；21:49 CST；同 gate env；非新 lib）

- `[p77][diag] k cosine=0.999994746 rmsa=0.853333 rmsb=0.853408 | worst k rows: r86=3.5275e-03 r28=3.4535e-03 r75=3.3995e-03 r31=3.3873e-03 r78=3.3855e-03`
- `[p77][diag] v cosine=0.999999979 rmsa=0.175792 rmsb=0.175792 | worst v rows: r28=1.1927e-03 r37=1.1824e-03 r86=1.1595e-03 r78=1.1491e-03 r71=8.7630e-05`
- `[p77][diag] mlp delta cosine=0.999981190 rmsa=10.439890 rmsb=10.439317`
- k worst rows ~3.5e-3（一致分佈、無單一異常 row；rms 幾乎相等）；v worst rows ~1.2e-3（少數 row）→ 差異係普遍性 small-noise，不是個別 row/operator 錯。
- forward rc=0 wall 0.72 ms、finite True/True。

### 3.5 與 Phase 74/75/76 對照（冇 fused-on timing，因為 gate FAIL）

| 量 | p74 old step1 | p75 old_res8 avg | p75 micro3_res8 | p76 default-off step1 | **p76 fused-on（radix-2）** | **p77 fused-on（radix-4）** |
|---|---|---|---|---|---|---|
| forward ms | 26,092.0 | 26,069.7 | 25,068.9 | 26,083.7 | 未做（parity FAIL） | **未做（parity FAIL）** |
| attn / kv / mlp | 16,717.7 / 3,619.0 / 3,434.4 | 16,857.8 / 3,512.6 / 3,412.6 | 16,843.7 / 3,440.6 / 3,415.0 | 16,723.2 / 3,607.2 / 3,432.5 | — | — |
| VRAM peak MiB | 23,795 | 24,318 | 26,022 | 23,795 | — | — |
| host avail min MiB | 27,559 | 27,421 | 27,319 | 27,445 | — | — |
| power peak W / temp | ≤383 / ≤64 | 401 / 69–70 | 403 / 70 | 392 / 63–64 | — | — |
| latents | anchor | a211c114… | a211c114… (bit-identical to old) | be08db94… = p74 old_step1 byte-identical | — | — |
| **parity gate（fused vs dense）** | — | — | — | — | k 1.396 / v 1.308 / delta 1.562 FAIL | **k 3.24e-3 / v 2.07e-4 / delta 6.13e-3 FAIL** |

- fused-on 預期節省（若 parity 修好）：p73 warm miniharness KV 6.7 ms / MLP 2.49 ms（R=64 微型 harness，不可外推 p10 chunk-level）；p10 的 kv 3,607 / mlp 3,432 ms 係 block-level 成本。**Phase 78 修好後再量**。

### 3.6 事故 / 停止情況

- **0 事故**：2 個 GPU run（2 個 tiny gate）全部 rc=0、GATE PASS、parity gate FAIL（fail-closed 生效）；**冇 segfault / timeout / reset 0→1 / Oops / OOM / SSH hang / zombie**；**0 retry**；單 process/queue/handle；`xpu-smi ps` No data；owner healthy 3 全程。
- **停止點**：`p77_radix4_gate` parity FAIL → 依 rules 停手、沒有跑 1-step（曾 ask coordinator）；coordinator 允許 1 次 extra tiny gate 試修 rope → `p77_radix4_rope_gate` 仍 FAIL（數字不變）→ 依 coordinator 規則 3 停手：**冇 1-step、冇 8-step、冇 R=8192、冇 retry**。
- 收尾 health（22:15:48 CST）：resets 0、oops 0、oom 0、zombies 0、healthy 3、GPU idle 228 MiB、temp 42 °C、avail 29,157 MiB、uptime 9:21（連續、冇 reboot）、leftover p11 python=0；`/tmp/xuan-xpu-p77`、`p76`、`p75` 保留。
- 未做 sysfs reset / reboot / poweroff / kill owner；冇兩個 GPU process 同時；冇改 owner 模型/venv/容器/系統；冇改 bot-2/NIMNIM 原檔；**冇 commit**。

---

## 4. 解釋與限制

1. **radix-4 ConvRot 係正確的**：v（cast 後直接 vscale→f16，唔經 rope）relL2 2.07e-4 → ConvRot + quant 對；k/delta 3.2e-3/6.1e-3 係另一回事（見 4）。p10 validated dense 唔受影響（未改）。
2. **bot-2 scalar radix-4 唔等價 ESIMD**（§2.2 CPU）：`radix4_convrot_f32`（host ref）同 7 個 lane-0 serial device sites 用嘅 scalar loop 冇內層 `m` loop → stride>=4 只 touch 1/stride 元素；CPU relL2 0.981 vs ESIMD。**只有 p71 WG-parallel helper（我改的）係 exact 0.0**。Gate env 有 `P71_OPT_PAR=1` → 走 WG-parallel → ConvRot 正確；**P71_OPT_PAR=0（serial）路徑現時會用 bot-2 的唔完整 scalar loop → 未驗、預期唔 parity**（Phase 78 修：為 7 個 lane-0 site + host ref 補 `for m in 0..stride-1` 內層 loop）。**注意：呢個係 bot-2 交付的靜態 bug，唔係 port 錯**。
3. **parity gate 容差 3e-3**（p73 harness style）：k 3.24e-3、delta 6.13e-3 仍略高（k 1.08×、delta 2.04×）；cos 0.99998–0.999995 → 唔係 tolerance 邊界，係「近似但唔夠近」。
4. **剩餘差异的歸因（未解）**：
   - p77 radix-4 only（21:42）∶k 3.242595e-03、v 2.069456e-04、delta 6.133860e-03。
   - p77 rope bf16-intermediate（21:55）∶**逐位相同** → edit 冇量測效果。
   - 靜態分析：dense p10 的 rope（p13d vendor-matching：`(bf16)(buf*rstd*nw)`、cos/sin bf16、`p0=(bf16)(x0*c)`、`head[j]=(bf16)(p0+x1*(-sn))`、`head[d>=rot]=(bf16)buf[d]`，然後 gather 到 f16）vs fused 舊的 f32 rope（`qv0=qrow*q_inv*qn`；`(f16)(qv0*c - q1*sn)`）→ CPU 模擬差異 ~3.8e-3 relL2（與 k 3.24e-3 同量級）。
   - 但 apply bf16-intermediate 後冇變 → 可能 (a) edit 未進入實際執行的路徑（device 代碼冇生效？SPIR-V section 有變 0xccf90→0xce360，理論上生效了；可能執行的是另一條路徑/另一個 kernel 版本），或 (b) 剩餘差异其實唔係 rope 算術（example：fused 的 `q_inv`/`k_inv` 用 double qsq 再 cast；dense 用 f32 sequential sum → 1e-7 級，唔夠解釋 3e-3），或 (c) **dense 的 bf16 qkv 在 fused 路徑由 f16 直接輸出 → bf16 值是 dense 的 rope 結果 bf16-round；fused 的 f16 值 = f32 精確 → 差一個 bf16 rounding ~1.68e-3**（已備好 `p77_dit_perf_opt_rope_bf16out_pending.patch`：連 output 都 bf16 round 一次再 f16，CPU 模擬 ~1.68e-3；但未 build/未跑）。
   - **MLP delta 6.13e-3**：fused MLP 用 `f32_fc1_output=true`（xpu_i8_gemm_f32 → f32 fc1 → fast f32in epilogue），dense 用 `xpu_i8_gemm_bf16`（fc1 bf16）→ **fc1 的 bf16 中間 rounding 唔同**（係 p67 的故意改動「f32 fc1 output avoids bf16 intermediate rounding」）。呢個係融合路徑的**算術設定差異**（非 bug）：若追求 vs dense parity，要考慮 fused 使用 bf16 fc1 或將 gate 對照改為 f32 fc1 reference（Phase 78 decision）。
5. **未改 default-off 路徑**：p10 integration `p10_long_dit.cpp` 34ba5c93… 未改、toggles 預設 off、`dit_perf_opt.hpp` 未改；libp10dit.so 的新舊版本（dfe4d065 → 93573300 → e2da218a）的 default-off 路徑 source 未改（但 p77 未再跑 default-off smoke；p76 default-off smoke + 1-step anchor 已驗 bit-identical）。
6. **VRAM budget（fused-on，估算、未實測）**：p76 1-step dense peak 23,795 MiB + wrapper scratch（R=8192 時 KV ~378 MiB、MLP ~1,498 MiB）≈ 25.7 GiB < 28 GiB；micro3 的 chunk16384（micro bit1 + fused MLP）估 ≈ 27.5 GiB 窄；fused KV 唔可與 micro bit1 同時開（fail-closed）。本階段 tiny smoke 的 VRAM peak 20,783/21,034 MiB（load 權重階段 18.47 GiB + ws 28.9 MiB）。
7. **fused KV 與 P11_ATTN_MICRO bit1**：p10 fail-closed 停用（log once）；`P10_USE_FUSED_MLP=1` 可與 micro bit1 共存（MLP 唔依賴 qkv）。
8. **`P10_FUSED_PARITY_GATE=1` gate 行為**：每 chunk 對 dense 做 relL2 gate（KV k/v、MLP delta ≤3e-3 + nonfinite 0 + pad_mismatch 0）；FAIL → dense re-materialise + toggle off process 剩餘 blocks（本階段兩次 run 都係 layer 0 gate FAIL 後 49× disabled）；**fail-closed 生效**。
9. **CPU 檢驗只係 Python（無 numpy 在 host）**：用純 Python 重現 ESIMD `radix4_stage` 語意（`select<Stride,1>` = `Stride` 連續元素的 vector）；結果見 `logs/cpu_parity_check.txt`。
10. **未做**：fused-on 1-step/8-step、R=8192、omni 對照、ASan build、no-gpu preflight/rehearse/reject（p76 tree 沒有該 harness；p73 才有 miniharness 的 preflight）、fused-on default-off smoke 重跑。**未改任何 owner/system/bot-2 檔**；B70 保持開機。

---

## 5. 下一步（Phase 78 候選）

1. **先解 §4.4 謎題（最重要）**：確認 rope bf16-intermediate edit 有冇真正進入執行路徑（device-IR 檢視或 dump fused qkv pre-rope / post-rope 對照 dense；例如用 `P10_DUMP_QKVROPE`（dense）與 fused 的 dbg dump 對比；或加一行 dbg print）。若 edit 生效了而數字不變 → 剩餘差异來自別處（例如**output bf16 rounding**：apply pending `p77_dit_perf_opt_rope_bf16out_pending.patch`（`cbe5c6a2…`，未 build/未跑）；CPU 模擬 ~1.68e-3）。
2. **MLP delta 6.13e-3**：檢視 `f32_fc1_output=true`（fused fc1 f32 GEMM）vs dense `xpu_i8_gemm_bf16`（fc1 bf16）的 bf16 intermediate rounding；如要 vs dense parity，在 gate/fused 設 `f32_fc1_output=false` 或改用 f32 對照（注意 p67 係為 ref parity 才改 f32）；或將 gate reference 換成 f32-fc1 的 dense 版本。
3. **修 bot-2 scalar radix-4 loop**：為 host `radix4_convrot_f32` 與 7 個 lane-0 serial device sites 補 `for (int32_t m = 0; m < stride; ++m)` 內層 loop（= 我 p71 helper 的寫法）；CPU re-verify 0.0 relL2 vs ESIMD；P71_OPT_PAR=0 路徑再驗。
4. **若 tiny gate PASS（≤3e-3 並全 finite）**：一次 **1-step** fused-on res_multistep cell（1344×768/124f/S=37740/seed4242/--stage dit/P10_VSCALE=2^-12；P10_USE_FUSED_KV=1 P10_USE_FUSED_MLP=1 P11_ATTN_MICRO=0；timeout 300–600 s INT+45 s grace；單 process/queue/handle；monitor/gate 完整；量 forward/attn/kv/mlp/other timing、latents vs p74 old_step1 anchor（sha256 `be08db94…`、relL2/cos/finite）、VRAM/host/power/temp/resets/health）。**唔好**一次過 8-step / R=8192（Phase 78 之後）。
5. **Phase 78 full**：8-step fused A/B vs old（26,069.7 ms/step）/ micro3（25,068.9 ms/step）/ omni（23,045 ms/step cold）；R=8192 end-to-end；closed sidecar residual；p50c/d/e；av-vd/vae；B18/B19；phase51 patch。
6. 保持 toggles default off、default-off path bit-identical、fail-closed、event/WI≤98,304/SLM≤131,072 B、device pointer/workspace 不變；不 commit。

---

## 6. 交付物

- `XPU_PORT_PHASE77.md`（本檔）。
- `xpu/phase77/patches/`：`README.md`、`p77_dit_perf_opt_radix4_reconcile.patch`（380 行）、`p77_dit_perf_opt_rope_bf16_intermediate.patch`（176 行）、`p77_dit_perf_opt_rope_bf16out_pending.patch`（79 行；pending，未 build/run）、`p77_dit_perf_opt_all_built.patch`（509 行）。
- `samples/p77_fused_radix4/`：
  - `tree/{dit_perf_opt_p76_orig.cpp（ee7b38f1…）, dit_perf_opt_p77_radix4_only.cpp（f12af31a…）, dit_perf_opt_p77_rope_intermediate_built.cpp（6bbb284b…）, dit_perf_opt_p77_rope_plus_bf16out.cpp（cbe5c6a2…）, dit_perf_opt.hpp（e50d9d3d…）, p10_long_dit_dbg_diag.cpp（183509be…）, p77_build_p10.sh, p77_run_gate.sh}`。
  - `logs/{build_p10_p77.log, build_p77_dbg.log, cpu_parity_check.txt, diag_p77_diag_evidence.txt, run_p77_radix4_gate.log, run_p77_radix4_rope_gate.log}`。
  - `runs/{p77_radix4_gate, p77_radix4_rope_gate}/{run.log, gate.log, env_snapshot.txt, rc.txt, wall.txt, mon.log, mon_summary? (mon 未 standalone json), host_mem.log}`（**smoke npy 唔含在 tar 的 out/ 路徑**；見 `smoke/`）。
  - `smoke/{smoke_p77_radix4, smoke_p77_rope, smoke_p77_diag}.{vo,ao}.npy`。
  - `p77_summary.json`。
- B70 `/tmp/xuan-xpu-p77` **保留**（build、src_p77、src、runs、logs、out、te_124f、work、p77_*.sh、p74/p75/p76 helpers）；`/tmp/xuan-xpu-p76`、`/tmp/xuan-xpu-p75` 未改、保留；`/tmp/xuan-xpu-p77/build/{libp10dit.so（e2da218a…）, libp10dit_dbg.so（dec6a994…）, libp10dit_p76.so.bak（93573300…）, libp10dit_p75.so.bak（150c75a4…）, libp6dit.so（667d4b38…）}`。
- worktree 只有新檔（`XPU_PORT_PHASE77.md`、`xpu/phase77/`、`samples/p77_fused_radix4/`），**未 commit**；bot-2 / NIMNIM 原檔未改；owner venv/模型/容器/系統未改。

**參考命令（重現）**
```bash
# tree（B70）
ssh b70 'cp -a /tmp/xuan-xpu-p76 /tmp/xuan-xpu-p77 && rm -rf /tmp/xuan-xpu-p77/runs/* /tmp/xuan-xpu-p77/out/*'
# build（B70）：src_p77/dit_perf_opt.cpp -> src；p77_build_p10.sh
ssh b70 'cd /tmp/xuan-xpu-p77 && bash ./p77_build_p10.sh'   # rc=0, 0 error, 4 warn, md5 93573300... (radix-4 only) / e2da218a... (rope bf16-intermediate)
# tiny parity gate（B70；1 handle/process；timeout 300 s INT+45 s grace）
ssh b70 'cd /tmp/xuan-xpu-p77 && P11_ATTN_MICRO=0 P10_USE_FUSED_KV=1 P10_USE_FUSED_MLP=1 P10_FUSED_PARITY_GATE=1 P68_OPT_FAST=1 P68_OPT_TILE=1 P71_OPT_PAR=1 P68_OPT_WARMUP=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 timeout -k 45 --signal=INT 300 bash ./p77_run_gate.sh p77_radix4_gate 300 p74_smoke.py build/libp10dit.so out/smoke_p77_radix4 128 0'
#   extra tiny gate (coordinator B; rope bf16-intermediate lib): tag p77_radix4_rope_gate, out/smoke_p77_rope
# diag（libp10dit_dbg.so）：P77_DIAG=1 + 同 gate env -> [p77][diag] lines
# CPU parity check：見 logs/cpu_parity_check.txt（純 Python 重現 ESIMD radix4_stage 語意）
# health：sudo -n dmesg | grep -c "Engine reset"; ...; xpu-smi stats -d 0
```

---

**Attribution**：Original code, Apache-2.0, derivative of xuan's DiT design facts（radix-4 Kronecker H4^d ConvRot 源自 xuan `convrot_quant.hip` / p10 ESIMD `fused_prologue_esimd.cpp`；bot-2 的 Phase 77 修正唯讀參考）。Public information only; no ComfyUI code copied; no private files/keys/personal data; not committed.
