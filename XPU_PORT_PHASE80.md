# XPU 第八十階段：Roadmap M1.2 — full `p10`（R=8192）**MLP-only fused**（`P10_USE_FUSED_MLP=1, P10_USE_FUSED_KV=0`）安全驗證與效能／VRAM／WI 檢查：**靜態發現並修好 full-shape 的 fused-MLP delta chunk-ownership（OOB）bug（Phase 79 video NaN 的根因）→ 單次 gated 1-step MLP-only cell：GATE PASS、rc=0、latents 全 finite（0 NaN）、video relL2 1.51e-2／cos 0.99992 vs dense anchor，但 **mlp 44,139.5 ms vs old 3,432.5 ms（12.9× 慢）**、forward 66,496.2 ms vs old 26,083.7 ms → 依 M1.2 止損線（fused 需省 ≥1.2 s/step）**結案、不收割、不 retry、不做 8-step／R=8192**；0 事故**

日期：2026-12-25～26（CST 00:45–01:30；UTC 16:45–17:30）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p80`（由 `/tmp/xuan-xpu-p79` `cp -a` 派生；**保留**）；`/tmp/xuan-xpu-p79`、`p78`、`p77`、`p76`、`p75` 未改 · bot-2 / NIMNIM 原檔唯讀 · 未改 owner venv／`~/h3-intel`／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit。

環境：B70 Arc Pro B70（256 CU）、oneAPI DPC++ 2026.2.1、oneDNN 2026.1.1、owner venv torch 2.15.0+xpu、xpu-smi 2.2.0、uptime 11:59→12:12（連續、冇 reboot）。**pre-run baseline（01:05 CST）resets=0 / Oops=0 / OOM=0 / zombies=0 / healthy=3 / GPU idle 228 MiB / temp 40 °C / host avail 29,119 MiB / leftover=0 / xpu-smi ps nodata=1。**

> **本階段一句話**：p80 tree 由 p79 `cp -a`（lib `fbee47e1…` 可用），靜態走 `P10_USE_FUSED_MLP=1, P10_USE_FUSED_KV=0, P10_FUSED_FC1_F32=0, P11_ATTN_MICRO=0` 的 full p10 route：檢查到 **fused MLP wrapper 的 row-tile（rt=64）→ 每 launch 16,384 WI ≤98,304、SLM 131,072 B ≤131,072 B（合規）**；但**讀碼發現一個只在 full shape 出現的整合 bug**：`w.delta` 係 `[R, hidden]`（88.1 MB）但 Phase-76 整合在 chunk 迴圈後用 `w.delta + r0*HIDDEN` 做 gated residual → r0>0 時 **OOB 讀（最多 row 37,739 vs 8,192-row buffer，~159 MB 越界）**、chunk-0 又被餵「最後 chunk」的 delta；tiny gate（S==R==128）見唔到 → 呢個就係 Phase 79 full-shape video NaN（524,352 NaN）的根因（**唔係 KV 引起**；fused KV 只係慢 131.7 s vs dense 3.6 s）。**PHASE80 最小修正**（只改 `if (fused_mlp)` 分支：每 chunk wrapper 後即時 `gated_residual_p5(w.delta, …)`；gate 改 per-chunk 對 dense `dd + r0*HIDDEN`；default-off dense 路徑不變；fail-closed 保留）→ `icpx -fsycl -O3` rebuild **rc=0 / 0 error / 4 warning（同 p79 的 4 個）**、lib md5 **7e92265763d628acb239fffb522c54f7**。**一次 gated full p10 1-step MLP-only cell `p80_mlp_only_step1`（1344×768/124f/S=37740/seed4242/--stage dit/P10_VSCALE=2^-12；timeout 600 s INT+45 s grace；單 process/queue/handle；monitor+gate）：rc=0、wall 77.48 s、GATE PASS（resets 0→0 / oops 0→0 / oom 0→0 / zombies 0→0 / healthy 3→3）；forward 66,496.2 ms（attn 16,583.9 / kv 3,479.3 / mlp 44,139.5 / upload 88.2；final 80.4）；latents 全 finite（video 0 NaN／3,580,416、audio finite；sha256 `bdcd1dcb…`）；vs anchor `be08db94…`（p76_off_step1）：video relL2 1.510e-2／cos 0.9999229／maxabs 0.2433；audio relL2 2.574e-2／cos 0.9996700；VRAM peak 24,827 MiB（<28 GiB）、host avail min 27,344 MiB、power peak 394 W（avg 210.5）、core 60 °C / mem 56 °C、util avg 90.1%。MLP 44.14 s vs old dense 3.43 s（**12.9× 慢**）：P68PROF 證實 rt=64（128 tiles/chunk、29,500 fc1 + 29,500 fc2 GEMM calls/forward）→ 權重重讀 148 GB/layer、7,398.8 GB/forward；prologue 17.29 s + gemm 14.61 s + epilogue 10.20 s + alloc_free 1.63 s。**依 Roadmap M1.2 止損線（fused MLP+KV 需省 ≥1.2 s/step）→ MLP-only 反而 +40.7 s/step → 結案、不收割**；1-step 後停手：**0 retry、冇 8-step、冇額外 shape**。**GPU runs = 1**（本階段）；0 事故、收尾 B70 健康（resets 0→0、healthy 3、GPU idle 228 MiB、host avail 29,039 MiB、uptime 連續）。**

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 290，Roadmap M1.2）** | (1) `/tmp/xuan-xpu-p80`（p79 `cp -a`），靜態檢查 MLP-only full p10 route／WI／SLM，如見明顯 full-shape bug 可先靜態修（minimal，不改 default-off、保留 fail-closed／workspace bounds／SLM／WI 安全）；build/preflight；(2) **一次** gated full p10 1-step res_multistep MLP-only cell（`P10_USE_FUSED_MLP=1 P10_USE_FUSED_KV=0 P10_FUSED_FC1_F32=0 P11_ATTN_MICRO=0`；KV fused off、micro bit1 off；timeout 600 s INT+45 s grace；單 process/queue/handle；monitor/gate）；(3) 文件 `XPU_PORT_PHASE80.md`、`xpu/phase80/patches/`、`samples/p80_fused_mlp_p10/`；不 commit。 |
| **Roadmap M1.2 對照** | M1.2 要求「現在立即先跑 Mixed Path A/B：`P10_USE_FUSED_MLP=1, P10_USE_FUSED_KV=0` 在 full `p10`（R=8192）」、「檢查 R=8192 下的 WI 數量（Persistent WG／grid-stride，避免超 98,304）」、「消除 Cold JIT 假象（oneDNN primitive cache 100% 命中）」、「止損線：R=8192 warm 下 fused MLP+KV 合計省不到 1.2 s/step 就結案」。**本階段對應**：✅ MLP-only full p10 1-step 已跑（KV=0、MLP=1）；✅ WI 檢查：wrapper 用 row-tile（rt=64），每 launch 16,384 WI（≤98,304）；✅ 非 bit-identical 但 finite、parity 數字記錄（video relL2 1.51e-2 / cos 0.99992）；✅ warm 穩定（cache_miss 只有首 layer 2 個 warmup/miss，其後 0）；❌ **止損線：mlp 由 3.43 s → 44.14 s（+40.7 s/step）→ 結案、不收割**。 |
| **p80 tree 準備** | `cp -a /tmp/xuan-xpu-p79 /tmp/xuan-xpu-p80`（103 MB；`build/libp10dit.so` = p79 `fbee47e1…` 保留為 `build/libp10dit_p79.so.bak`；p79 本身未改、md5 不變）；`work/xpu/phase11/p11_run.py`、`te_124f`、`phase11/p11_run.py` 都在。新 scripts：`p80_build_p10.sh`、`p80_run_cell.sh`（p79_run_cell.sh 改 R/name；env snapshot 加 `P10_USE_FUSED_KV/MLP`、`P10_FUSED_FC1_F32`、`P68_OPT_*`、`P71_OPT_PAR`、`P69_*_SLM_CAP`、`P66_PROFILE*`、`P10_FUSED_PARITY_GATE`）、`p80_run_gate.sh`（copy p79）、`p80_launch.sh`、`p80_patch.py`、`p80_latent_cmp.py`。 |
| **靜態檢查：MLP-only full p10 route（1）** | `p10_block`（p10_long_dit.cpp）：`want_fused_kv = P10_USE_FUSED_KV`（=0）→ `fused_kv=false`（dense KV/Q pass 不變）；`fused_mlp = P10_USE_FUSED_MLP=1 && g_fused_state_ok`（true）；`P11_ATTN_MICRO=0` → `g_micro_ok=false`；`P10_FUSED_FC1_F32` unset/0 → `fcfg.f32_fc1_output=false` → fc1 GEMM bf16 out（`xpu_i8_gemm_bf16`）→ fast epilogue（bf16in）。fused config log 實際：`[p10][fused-config] f32_fc1_output=0 (P10_FUSED_FC1_F32=0; Option A default bf16 fc1)` ×50。**`P10_FUSED_PARITY_GATE` 未開**（同 p79 的 1-step cell；免多一次 dense pass／host relL2 影響 timing；所以本 run 冇 per-layer gate 數字）。 |
| **靜態檢查：row tiling / WI / SLM（2）** | `launch_fused_mlp_swiglu`：`cap = kMaxWorkItemsPerLaunch = 98,304`；`slm_cap = min(kMaxSlmBytes 131,072, device local_mem_size, P69_MLP_SLM_CAP)`；`opt_fast=P68_OPT_FAST=1` → `opt_tile=true`；`slm_prologue_per_row = (256+256)*4 = 2,048 B`、`slm_epilogue_per_row = 256*4 = 1,024 B`；`rt_pro = min(R, 98304/256, 131072/2048)=64`、`rt_epi = min(R, 98304/256, 131072/1024)=128` → **rt = 64**（cap WI: `98304/256=384`；cap SLM: `131072/2048=64`；SLM 係限制）。**實際 run 的 `[P68PROF] mlp tile plan: R=8192 rt=64 tiles=128 prologue_slm=2048 B/row epilogue_slm=1024 B/row fc1_f32=0 opt_tile=1 opt_fast=1 slm_cap_hw=131072 slm_cap_used=131072 slm_total=131072 opt_par=1 warmup=1`（250 次 wrapper call 全部一樣）** → **每 launch：prologue `64*256 = 16,384 WI`、epilogue `64*256 = 16,384 WI`、SLM per launch `64*2,048 = 131,072 B`（= cap，剛好）／epilogue `64*1,024 = 65,536 B`；fc1/fc2 GEMM 係 oneDNN/XMX（無 SYCL WI cap）**。全程 ≤98,304 WI、≤131,072 B。 |
| **靜態檢查：launch 數量／權重重讀（3）** | S=37,740、R=8,192 → 5 chunks（4×8,192 + 4,972）。每 chunk：128 tiles（chunk 4：77 tiles×64 + 1 tile×44 = 78 個 tile-last-44）。每個 tile：1 prologue launch + 1 fc1 GEMM call + 1 epilogue launch + 1 fc2 GEMM call。**per-forward：wrapper 250 calls、prologue 29,500 launches、epilogue 29,500 launches、fc1 29,500 GEMM calls、fc2 29,500 GEMM calls（共 177,000 SYCL kernel launches）。** 權重重讀：fc1 154.1 MB/tile → 19.7 GB/chunk → 98.4 GB/layer → 4,922 GB/forward；fc2 77.1 MB/tile → 9.9 GB/chunk → 49.2 GB/layer → 2,461 GB/forward；**合計 148.0 GB/layer、7,398.8 GB/forward**（vs dense：M=8192 GEMM，權重重讀一次/chunk → ~0.6 GB/layer）→ **呢個係 mlp 12.9× 慢的設計性原因**（非 bug；rt=64 的 tile 令 GEMM M=64、每 tile 重讀整份 int8 權重）。 |
| **靜態檢查：row_offset／mod_row 一致性（4）** | dense：`launch_fused_rmsnorm_mod_convrot_quant_i8(w.x + r0*HIDDEN, …, w.mod_row + r0, …)` → kernel `mr = mod_row[row]`；fused：p10 傳 `w.x + r0*HIDDEN`、`mod_row=w.mod_row`、`row_offset=r0` → wrapper 內 `mod_row[row_offset + wid_tile]` = `w.mod_row[r0 + wid_tile]` → **一致**。shift/scale tables = `w.mod6[3]/[4]`、`tab = mr*K` 兩路一致。`x_chunk` offset、`d_qi8 + r0'*hidden`、`d_fc1 + r0'*fc1_combined`、`d_sq8 + r0'*ffn`、`d_qscale/d_sq_scale + r0'`、`delta_out + r0'*hidden`（0..rows）全部在 `[R,*]` 之內（last chunk 4,972 rows ≤ R）。 |
| **靜態檢查：找到的 full-shape bug（PHASE80 FIX）** | **`w.delta` 係 `[R, hidden]`（`p10_ws_alloc` line 507：`R*HIDDEN*2` = 88.1 MB @R=8192）**，但 Phase-76 的 fused-MLP 整合在 **chunk 迴圈之後** 才做：`for r0…: gated_residual_p5(w.delta + r0*HIDDEN, gate_mlp, w.mod_row + r0, w.x + r0*HIDDEN, rows, …)`，而 wrapper 係 `delta_out=w.delta`、每次 chunk 都寫 `w.delta[0..rows)`（`row_offset` 只影響 mod_row lookup）→ (a) **r0>0 的 chunk 1..4 讀到 `w.delta` 之後 ~159 MB 的越界位址（最多 row 37,739 vs 8,192-row buffer）** → 讀到 stale/未初始化 USM → garbage residual → NaN 傳播；**Phase 79 full-shape video NaN（524,352/3,584,256、channel 7–13／frame 7–13、finite=False；audio relL2 4.06）就係呢個整合 bug**（唔係 KV：fused KV 寫 kf/vf 用 `row_offset` 正確、tiny gate k 1.07e-3 PASS；KV 只係慢）；(b) chunk 0 的 residual 被餵「最後 chunk」的 delta（overwrite）→ chunk 0 錯值。**tiny gate（S=128=R=128、1 chunk）見唔到**（`w.delta` 剛好 = `[S, hidden]`、`r0` 只有 0）→ PASS 2.84e-4。 |
| **PHASE80 FIX（最低限度、integration only）** | 只改 `p10_long_dit.cpp` 的 `if (fused_mlp) { … }` 分支（p79 `ef906d29…` → p80 `66897467…`；patch `p80_p10_long_dit_mlp_delta_fix.patch`，88 行、2 hunks）：**每 chunk 的 wrapper 返回之後，即時 `gated_residual_p5(dsrc, gate_mlp, w.mod_row + r0, w.x + r0*HIDDEN, rows, HIDDEN, q)`**（dsrc = `w.delta` = 此 chunk 的 `[rows, hidden]` PURE delta；與 dense 序列 `fc2 GEMM → gated_residual_p5` 每 chunk 一次完全相同）；移除 chunk 後的 `use_fused_delta` 迴圈；gate（`P10_FUSED_PARITY_GATE=1`，default off）：層內先 `p10_dense_mlp_pass(…, dd)`（`dd [S,hidden]`，只在 gate on 時 allocate）→ 每 chunk `p10_buf_relL2(w.delta, dd + r0*HIDDEN, rows*HIDDEN, 1)` ≤3e-3、nonfinite 0 → FAIL 則用 `dd` slice 做該 chunk 的 residual 並 `g_fused_state_ok=false`（之後 layer 走 dense）；log line 加 `chunk_rows=r0..r0+rows`；fail-closed：wrapper false → `mlp_ok=false; g_fused_state_ok=false; g_fused_abort=true` → `p10_forward` abort（不變）。**default-off dense 分支／KV/Q pass／final layer／workspace 大小／gate 門檻／WI·SLM caps 全部不變；無新 kernel。** |
| **build / preflight** | `p80_build_p10.sh`（同 p79 flags：`icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p10_long_dit.cpp src/dit_perf_opt.cpp src/p11_attn_micro.cpp -o build/libp10dit.so -I $DNNL_INC -L $DNNL_LIB -ldnnl -Wl,-rpath,$DNNL_LIB -ldl`）：**rc=0、0 errors、4 warnings**（`'main' macro redefined`×2（p6_dit.cpp:47）、`self-comparison always evaluates to true`×2（p10_long_dit.cpp:733）——同 p79）；**lib md5 `7e92265763d628acb239fffb522c54f7`**（2,088,336 B）；`nm -D` xpu_i8_gemm symbols=2、p10 api symbols=3、ldd dnnl=1；`ctypes.CDLL` loads OK（p10_forward/p10_reset/p10_open 存在；無 GPU）。**冇 `--no-gpu` harness**（p79/p80 tree 冇）→ preflight = build + static route 檢查 + CDLL load；**唔另做 tiny GPU smoke**（本階段只准一次 gated run，該次就係 full p10 1-step cell）。 |
| **單次 gated full p10 1-step MLP-only cell（`p80_mlp_only_step1`）** | env：`P10_VSCALE=0.000244140625`、`P11_ATTN_MICRO=0`、`P10_USE_FUSED_MLP=1`、`P10_USE_FUSED_KV=0`、`P10_FUSED_FC1_F32=0`、`P68_OPT_FAST=1`、`P68_OPT_TILE=1`、`P71_OPT_PAR=1`、`P68_OPT_WARMUP=1`、`P69_KV_SLM_CAP=65536`、`P69_MLP_SLM_CAP=131072`、`P66_PROFILE_MAIN=1`、`P66_PROFILE=1`、`P66_PROFILE_VERBOSE=1`（profile 只係 timing/print；冇 P10_FUSED_PARITY_GATE）；`p80_run_cell.sh p80_mlp_only_step1 600 1 res_multistep 0`（1344×768、124f、S=37,740、seed 4242、`--stage dit`、chunk 0→R=8,192、TE cache `te_124f`、lib `7e922657…`、單 process/queue/handle）。**rc=0、wall 77.48 s、GATE PASS（resets 0→0 / oops 0→0 / oom 0→0 / zombies 0→0 / healthy 3→3；latents stop line 有）**。**
| **timing（`p80_mlp_only_step1`）** | **forward 66,496.2 ms**（`attn 16,583.9 / kv 3,479.3 / mlp 44,139.5 / upload 88.2`；final 80.4；embed 176.6）；DiT part 76.6 s（load 8.9、text_refiner 0.73、sampler 66.9）；p10 reset chunk=0→R=8192：mem weights/ws/total MiB [18470.8, 2808.2, 21279.1]（同 p79）；`res_multistep step 0: sigma 1.00000 → 0.00000; x_v rms 2.2258 x_a rms 1.0577 finite=True/True`。**P68PROF 分解（250 wrapper calls）：wrapper 44,119.6 ms = prologue 17,286.8 + gemm 14,606.7（fc2 5,676.6 + fc1 ~8,930.1 推得）+ epilogue 10,201.1 + alloc_free 1,626.3 + other 398.7 + final_wait 0.1；gated_residual ~19.9 ms（44,139.5−44,119.6）。warm steady-state 每個 full chunk（8192 rows）=187.8 ms（prologue 73.8 / gemm 63.4 / epilogue 43.4 / alloc_free 7.0 / other 0.2），last chunk（4972 rows）=118.2 ms；first chunk =536.3 ms（cold JIT／first-call），最後 layer 第一個 chunk 218.9 ms（other 36.0）。oneDNN primitive cache：只有 2 個 miss（fc2 tile 0 first call 0.259 ms、M=44 tile 77 first call 2.109 ms），其後 29,500 calls 全部 hit（`impl='jit:gemm:any'`）→ **cold JIT 假象已消除**。** |
| **latents / parity** | **video NaN 0 / 3,580,416（finite=True；rms 2.2258）、audio finite（rms 0.2644）；sha256 `bdcd1dcba0e3d1568a3e8d29eee00cf3afe219d9955184a956f057fd2634a220`**。vs anchor `p76_off_step1`（p76 的 default-off dense 1-step，sha256 `be08db94…`）：**video relL2 1.510479e-2、cos 0.99992288、max_abs_diff 0.24328（bit_identical false）**；**audio relL2 2.573602e-2、cos 0.99966996、max_abs_diff 0.04657**。vs p79 fused-on（sha256 `2aa19875…`）：p79 video NaN；audio relL2 4.0585 / cos −0.0770（p79 係 garbage）。**註**：1.51e-2 唔係 bit-identical（fused MLP delta 層級 tiny gate 2.84e-4 × 50 層的累積效應；本 run 冇開 parity gate，所以冇 full-shape 每層 delta 數字）；cos 0.99992 為「整體方向正確、細節有小差」。 |
| **monitor / health** | raw samples 35；**VRAM peak 24,827 MiB**（<28 GiB；avg 22,113.5）、**host avail min 27,344 MiB**（max 29,093）、**power peak 394 W**（avg 210.5）、**core 60 °C / mem 56 °C**、util peak 100%（avg 90.1%）。gate：resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3；after snapshot GPU 回到 idle 228 MiB；host avail 29,039 MiB；uptime 12:12（連續、冇 reboot）；`xpu-smi ps` nodata=1；leftover python=0。** |
| **與 old / p76 / p79 對照** | old（`p76_off_step1`，default-off dense 1-step）forward 26,083.7 = attn 16,723.2 + kv 3,607.2 + **mlp 3,432.5** + upload 91.3；p79 fused-on（KV+MLP）forward 192,265.4 = attn 16,149.0 + kv 131,685.9 + **mlp 42,076.4** + upload 88.3；**p80 MLP-only forward 66,496.2 = attn 16,583.9 + kv 3,479.3 + mlp 44,139.5 + upload 88.2**。→ **MLP fused 係 old dense 的 12.86×（+40.71 s/step）；forward 係 2.55×**；KV 部分（dense，不變）3,479.3 vs 3,607.2（run variance）；attn（dense，不變）16,583.9 vs 16,723.2。p79→p80 MLP 42,076→44,140（+4.9%，run-to-run／P66_PROFILE 帶來的 print 開銷，非 bug）。 |
| **決議** | **MLP-only full p10 可行（finite、parity 有記錄），但 12.9× 慢、0 收益 → 依 Roadmap M1.2 止損線：結案、不收割**；**`P10_USE_FUSED_MLP`／`P10_USE_FUSED_KV` 保持 default 0**；**Phase-79 video NaN 根因已定：fused-MLP 整合的 `w.delta + r0*HIDDEN` 越界（非 KV）**；PHASE80 fix（`p80_p10_long_dit_mlp_delta_fix.patch`）已入 p80 tree（lib `7e922657…`），未 commit。**1-step 後停手：0 retry、冇 8-step、冇額外 shape。** |
| **健康（收尾 ~01:07 CST）** | resets **0→0**、Oops 0→0、OOM 0→0、zombies 0→0、healthy **3→3**；GPU idle 228 MiB；host avail 29,039 MiB；uptime 連續 12:12（冇 reboot）；leftover=0；`/tmp/xuan-xpu-p80`（+`p79`/`p78`/`p77`/`p76`/`p75`）保留。 |

---

## 1. 背景 / 本階段目標（item 290）

- Roadmap（`ROADMAP.md`，commit 92b778c）M1.2：在 full `p10`（R=8192 / 1344×768 124f res8 seed4242；實際 p10 runner 既有設定）先單開 `P10_USE_FUSED_MLP=1, P10_USE_FUSED_KV=0`（MLP 已過 gate），確認 Persistent WG／WI ≤98,304、量測 warm 單步收益與 VRAM 水位；若 fused MLP+KV 合計省不到 1.2 s/step 就結案；M1.1 KV k 已在 Phase 79 tiny gate PASS（k 1.071776e-3、v 2.069456e-4、delta 2.842292e-4，50 layers PASS、zero fail-closed）。
- Phase 79（`XPU_PORT_PHASE79.md`）：tiny gate PASS；但 conditional 1-step fused-on cell（KV+MLP 同時開）anomaly：forward 192,265.4 ms vs old 26,069.7 ms（7.4× slower；kv 131,685.9 / mlp 42,076.4 / attn 16,149.0）、video latents non-finite（524,352 NaN / 3,584,256）、audio finite relL2 4.06 → 停手，冇 8-step/R=8192/retry；fused toggles default off；B70 0 incidents、resets 0、healthy 3、GPU idle 228 MiB。
- 本階段目標：(1) `/tmp/xuan-xpu-p80`（p79 `cp -a`）＋靜態檢查 MLP-only full p10 route／WI／SLM；如見明顯 full-shape bug 可先靜態修（minimal、default-off 不變、fail-closed／workspace bounds／SLM／WI 安全）；build/preflight；(2) **一次** gated full p10 1-step res_multistep MLP-only cell；(3) 文件／交接；不 commit。
- 安全：單 process/queue/handle；timeout（1-step 600 s INT+45 s grace；不 SIGKILL in-flight）；VRAM<28 GiB；host RAM headroom（31 GB）；模型/owner 唯讀；任何 kernel launch ≤98,304 WI、SLM≤131,072 B；任何 segfault/timeout/reset(0→1)/Oops/OOM/SSH hang 立即停手、不 retry、不自行 reboot/poweroff、不 kill owner 容器。

---

## 2. 靜態分析（MLP-only full p10）與 PHASE80 FIX

### 2.1 route（實際跑到的路徑）

`p10_block`（`p10_long_dit.cpp`）讀 env：
- `P10_USE_FUSED_KV=0` → `want_fused_kv=false` → `fused_kv=false`；`P11_ATTN_MICRO=0` → `g_micro_ok=false` → dense KV pass + dense Q pass（`launch_fused_rmsnorm_mod_convrot_quant_i8` ESIMD prologue → `xpu_i8_gemm_bf16` qkv → `launch_qk_rmsnorm_rope_chunked`（p5_dit_run.cpp）→ gather；Q pass 加 sidecar `sdp_fp16` + `launch_convrot_chunked` + wo GEMM + `gated_residual_p5`）— 全部係 validated dense 路徑、本階段未改。
- `P10_USE_FUSED_MLP=1` + `g_fused_state_ok=true` → `fused_mlp=true` → `fcfg.use_xmx_gemm=true`、`fcfg.f32_fc1_output = (P10_FUSED_FC1_F32!=0)` = **false** → fc1 `xpu_i8_gemm_bf16`（bf16 out，Option A）→ fast bf16in epilogue（`launch_fused_mlp_epilogue_tile_fast_bf16in`）→ fc2 `xpu_i8_gemm_bf16`（bf16 out）。
- 實際 log：`[p10][fused-config] f32_fc1_output=0 (P10_FUSED_FC1_F32=0; Option A default bf16 fc1)` ×50（每層一次）；`[P68PROF] mlp tile plan: R=8192 rt=64 tiles=128 prologue_slm=2048 B/row epilogue_slm=1024 B/row fc1_f32=0 opt_tile=1 opt_fast=1 slm_cap_hw=131072 slm_cap_used=131072 slm_total=131072 opt_par=1 warmup=1`。
- `P10_FUSED_PARITY_GATE` **unset**（同 p79 的 1-step cell：免另一次 dense MLP pass／host relL2 影響 timing；所以本 run 只有 timing/quality 數字、冇 per-layer gate 數字）。

### 2.2 row-tile / WI / SLM（`launch_fused_mlp_swiglu` 的 `row_tile_for`）

- `cap = kMaxWorkItemsPerLaunch = 98,304`；`slm_cap = min(kMaxSlmBytes=131,072, device local_mem_size, P69_MLP_SLM_CAP=131,072) = 131,072`。
- `opt_fast=P68_OPT_FAST=1` → `opt_tile=true`（compact prologue）；`slm_pro = (256+256)*4=2,048 B/row`；`slm_epi = 256*4=1,024 B/row`。
- `rt = min(R, 98304/256=384, 131072/2048=64) = 64` → **每 chunk 128 tiles**；每 launch WI = `rt*256 = 16,384`（≤98,304，**6× 餘量**）；SLM per launch = `rt*2,048 = 131,072 B`（**剛好 = cap**；epilogue 65,536 B）。
- 沒有用到 Persistent WG／grid-stride：呢個 route 用 row-tile（rt=64）+ 每個 tile 一個 launch；每 launch WI 遠低於 cap。**結論：WI/SLM 安全（≤98,304 WI、≤131,072 B），但呢個 tiling 係效能殺手（見 §2.4）。**
- 若無 `P68_OPT_FAST`（p67 路線）：slm_pro=23,552 B/row、slm_epi=115,712 B/row → rt=1（8,192 tiles/chunk、WI=256、SLM 115,712 B）→ 更慢；本階段用 p73/p79 warm route（opt_fast/opt_tile/opt_par/warmup）。

### 2.3 row_offset / mod_row 審計

- dense（default-off）：`launch_fused_rmsnorm_mod_convrot_quant_i8(w.x + r0*HIDDEN, bw.n2, shift_mlp, scale_mlp, w.mod_row + r0, w.qi8, w.qscale, rows, HIDDEN, 256, EPS, &q)`；kernel（`fused_prologue_esimd.cpp`）：`mr = mod_row[row]`。
- fused：p10 傳 `w.x + r0*HIDDEN`、`mod_row=w.mod_row`、`row_offset=r0` → wrapper 內 `launch_fused_prologue_tile_compact(…, mod_row, row_offset + r0' , …, rows'=…)`，kernel `mr = mod_row[row_offset + wid]` = `w.mod_row[r0 + wid]` → **一致**。
- `shift_table`/`scale_table` = `w.mod6[3]`/`w.mod6[4]`；`tab = mr*K`（mr = mod_row 值 = r/3，0..5）→ 兩路一致。`x_chunk` offset、`d_qi8 + r0'*hidden`、`d_fc1 + r0'*fc1_combined`、`d_sq8 + r0'*ffn`、`d_qscale/d_sq_scale + r0'`、`delta_out + r0'*hidden`（0..rows）全部在 `[R,*]` 內；last chunk 4,972 rows：77 個 64-row tiles + 1 個 44-row（WI 11,264、SLM 90,112 B）。`n2`、把 `x` 重讀、`p71_butterfly_wg`（P71_OPT_PAR=1）→ 同 tiny gate 同一 kernel。

### 2.4 PHASE80 FIX：fused-MLP delta chunk-ownership／workspace-bounds（p10_long_dit.cpp）

**問題（full-shape only）**：`P10Ws::delta` 係 `[R, hidden]` per-chunk buffer（`p10_ws_alloc` line 507：`R * HIDDEN * 2` = 88.1 MB @R=8192）；Phase-76 的 fused-MLP 整合係：
```
for r0 in chunks: launch_fused_mlp_swiglu(q, w.x + r0*HIDDEN, dlw, shift_mlp, scale_mlp, w.mod_row, w.delta, rows, r0, fcfg, &mlpr)
if (use_fused_delta) for r0 in chunks: gated_residual_p5(w.delta + r0*HIDDEN, gate_mlp, w.mod_row + r0, w.x + r0*HIDDEN, rows, HIDDEN, q)
```
wrapper 寫 `delta_out[0..rows)`（= `w.delta` 開頭；`row_offset` 只影響 mod_row lookup）。所以：
- **r0>0（S=37,740 的 chunks 1..4）→ 讀 `w.delta + 8192*HIDDEN` … `+ 32768*HIDDEN`，越過 8,192-row allocation（最多 row 37,739；~159 MB OOB，含 garbage／stale USM）** → residual 加 garbage → NaN 傳播；
- chunk-0 的 residual 被餵「最後 chunk」的（被 overwrite 的）delta → 錯值。
- **tiny gate（S=128=R、1 chunk）見唔到**：`w.delta` 剛好 = `[S, hidden]`、r0 只有 0 → PASS（delta 2.84e-4）。→ **Phase 79 full-shape 1-step 的 video NaN（524,352 NaN；channel 7–13／frame 7–13）就係呢個整合 bug**；fused KV（寫 `kf/vf` 用 `row_offset` 正確）唔係 NaN 元凶，只係慢（rt=32，131.7 s）。

**FIX（最小；只改 `if (fused_mlp) { … }` 分支；patch `xpu/phase80/patches/p80_p10_long_dit_mlp_delta_fix.patch`，88 行、2 hunks）**：
1. **每 chunk wrapper 返回後即時 apply validated `gated_residual_p5(w.delta, gate_mlp, w.mod_row + r0, w.x + r0*HIDDEN, rows, HIDDEN, q)`**（dsrc = `w.delta` = 此 chunk 的 `[rows, hidden]` PURE delta）——與 dense 的 `fc2 GEMM → gated_residual_p5` 每 chunk 一次完全相同；移除 chunk 後的 `use_fused_delta` 迴圈。順序：wrapper 內部 `q.wait()` → `gated_residual_p5` submit（async）→ 下一 chunk `w.x + r0*HIDDEN` 係另一段 x，無資料相依；最後 `q.wait()`。
2. gate（`P10_FUSED_PARITY_GATE=1`，default off）：層內先 `p10_dense_mlp_pass(bw, w, q, dd)`（`dd [S,hidden]`，只在 gate on 時 allocate）→ 每 chunk `p10_buf_relL2(q, w.delta, dd + r0*HIDDEN, rows*HIDDEN, 1)` ≤3e-3 且 nonfinite 0 → PASS/FAIL；FAIL 時該 chunk residual 用 `dd + r0*HIDDEN` 並 `g_fused_state_ok=false`（之後 layer 走 dense）；log line 前綴相同、加 `chunk_rows=r0..r0+rows`。tiny gate（S=R）行為同以前（1 chunk）→ 2.84e-4 不變。
3. fail-closed：wrapper false → `mlp_ok=false; g_fused_state_ok=false; g_fused_abort=true; break` → `q.wait(); free(dd); return` → `p10_forward` abort（不變）。

**不變**：default-off dense 分支（`else` 起於 line 835）、KV/Q pass、final layer、workspace 大小、gate 門檻、WI/SLM caps、dit_perf_opt.cpp/.hpp（p79 `a479952b…`／`e50d9d3d…`）、p11_attn_micro.*、xpu_i8_gemm.cpp、p6_dit.cpp、p5_dit_run.cpp、fused_prologue_esimd.cpp、adaln_xpu.cpp、attn_*。無新 kernel。

### 2.5 build / preflight

- `p80_build_p10.sh`（B70；同 p79 flags）：**rc=0、0 errors、4 warnings**（`'main' macro redefined`×2（p6_dit.cpp:47）、`self-comparison always evaluates to true`×2（p10_long_dit.cpp:733））；**lib md5 `7e92265763d628acb239fffb522c54f7`**（2,088,336 B；p79 `fbee47e1…` 保留為 `build/libp10dit_p79.so.bak`）；`nm -D` xpu_i8_gemm symbols=2、p10 api symbols=3、ldd dnnl=1。
- **preflight（冇 GPU）**：p79/p80 tree **冇 `--no-gpu` harness**；做咗 build + static route/WI/SLM 檢查 + `ctypes.CDLL` load OK（p10_forward/p10_reset/p10_open 存在）。**冇另做 tiny GPU smoke**（本階段只准一次 gated run；該次就係 full p10 1-step cell）。
- p79 tree 未被改（md5 不變）；`/tmp/xuan-xpu-p80` 係獨立 `cp -a`。

---

## 3. GPU run 與結果

### 3.1 本階段全部 GPU runs（1 個）

| # | tag | lib | rc | 結果 |
|---|---|---|---|---|
| 1 | `p80_mlp_only_step1`（**唯一**；full p10 1-step MLP-only） | **7e922657…** | 0 | **GATE PASS**（resets 0→0 / oops 0→0 / oom 0→0 / zombies 0→0 / healthy 3→3）；wall 77.48 s；forward 66,496.2 ms（attn 16,583.9 / kv 3,479.3 / mlp 44,139.5 / upload 88.2；final 80.4）；latents 全 finite（video 0 NaN／3,580,416；audio finite）；vs anchor be08db94：video relL2 1.510e-2／cos 0.9999229；audio relL2 2.574e-2／cos 0.9996700；VRAM peak 24,827 MiB、host avail min 27,344 MiB、power 394 W、core 60 °C / mem 56 °C、util avg 90.1%。 |

> 冇其他 GPU run：冇 tiny smoke、冇 retry、冇 8-step、冇額外 shape。

### 3.2 `p80_mlp_only_step1`

- env：`P10_VSCALE=0.000244140625 P11_ATTN_MICRO=0 P10_USE_FUSED_MLP=1 P10_USE_FUSED_KV=0 P10_FUSED_FC1_F32=0 P68_OPT_FAST=1 P68_OPT_TILE=1 P71_OPT_PAR=1 P68_OPT_WARMUP=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 P66_PROFILE_MAIN=1 P66_PROFILE=1 P66_PROFILE_VERBOSE=1`（`P10_FUSED_PARITY_GATE` unset）。
- `p80_run_cell.sh p80_mlp_only_step1 600 1 res_multistep 0`（1344×768、124f、S=37,740、seed 4242、`--stage dit`、TE cache `te_124f`、lib `7e922657…`、chunk 0→R=8,192、單 process/queue/handle、timeout 600 s INT+45 s grace）。
- **rc=0、wall 77.478 s、GATE PASS**（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3；`stopping after latents` 有）；run log：`[orch] res_multistep step 0: sigma 1.00000 -> 0.00000; x_v rms 2.2258 x_a rms 1.0577 finite=True/True`；`[orch] sampling done in 66.9s; final latents video (1, 24, 37, 48, 84) audio (1, 32, 2, 207) finite=True/True`；`[orch] DiT part: 76.6s (load 8.9s, text_refiner 0.73s, sampler 66.9s; forward ms [66496.2] final ms [80.4])`；`[orch] p10 forward breakdown (ms/step): attn [16583.9] kv [3479.3] mlp [44139.5] upload [88.2]`。
- **timing 明細**：forward 66,496.2 ms；final 80.4 ms；embed 176.6 ms；upload 88.2 ms；text_refiner 0.73 s；sampler 66.9 s；DiT load 8.9 s；p10 reset 0.02 s（mem [18470.8, 2808.2, 21279.1] MiB，同 p79）。
- **P68PROF MLP 分解（250 wrapper calls）**：wrapper 44,119.6 ms = **prologue 17,286.8** + **gemm 14,606.7**（fc2 5,676.6 + fc1 ~8,930.1；fc1 bf16-Option-A 分支在 p79/p80 code 冇 verbose print，係推得）= **epilogue 10,201.1** + alloc_free 1,626.3 + other 398.7 + final_wait 0.1；gated_residual ~19.9 ms。steady chunk（8192 rows）187.8 ms（prologue 73.8 / gemm 63.4 / epilogue 43.4 / alloc_free 7.0 / other 0.2）；last chunk（4972 rows）118.2 ms；first chunk 536.3 ms（cold）；最後 layer 第一 chunk 218.9 ms（other 36.0）。**oneDNN primitive cache：只有 2 個 miss（fc2 tile 0 首次 0.259 ms、M=44 tile 77 首次 2.109 ms），其後 29,500 calls 全 hit、`impl='jit:gemm:any'`** → cold JIT 假象消除。
- **latents**：video (1,24,37,48,84) finite、0 NaN（rms 2.2258）；audio (1,32,2,207) finite（rms 0.2644）；`final_latents.pt` sha256 **`bdcd1dcba0e3d1568a3e8d29eee00cf3afe219d9955184a956f057fd2634a220`**。vs anchor `p76_off_step1/out/final_latents.pt`（sha256 `be08db94…`，default-off dense 1-step）：**video relL2 1.510479e-2、cos 0.99992288、max_abs_diff 0.24328、bit_identical false**；**audio relL2 2.573602e-2、cos 0.99966996、max_abs_diff 0.04657**。vs p79 fused-on（`2aa19875…`）：p79 video NaN（524,352）、audio relL2 4.0585／cos −0.0770。
- **monitor**：raw 35、**VRAM peak 24,827 MiB**（<28 GiB；avg 22,113.5）、**host avail min 27,344 MiB**（max 29,093）、**power peak 394 W**（avg 210.5）、**core 60 °C / mem 56 °C**、util peak 100%（avg 90.1%）。
- **health**：resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3；after snapshot GPU idle 228 MiB、host avail 29,039 MiB、uptime 12:12（連續）；leftover python=0；`xpu-smi ps` nodata=1。

### 3.3 對照表

| 項目 | old（`p76_off_step1`，default-off dense 1-step） | p79 fused-on（KV+MLP） | **p80 MLP-only（fixed lib 7e922657）** |
|---|---|---|---|
| forward ms | 26,083.7 | 192,265.4 | **66,496.2（2.55× old）** |
| attn ms | 16,723.2 | 16,149.0 | **16,583.9**（dense，不變） |
| kv ms | 3,607.2 | 131,685.9（fused KV，rt=32） | **3,479.3**（dense，不變） |
| mlp ms | **3,432.5** | 42,076.4 | **44,139.5（12.86× old；+40.7 s/step）** |
| upload ms | 91.3 | 88.3 | 88.2 |
| final ms | 81.3 | 79.0 | 80.4 |
| latents (video) | anchor be08db94 | NaN 524,352 / 3,584,256 | **finite、0 NaN**（sha256 bdcd1dcb…） |
| vs anchor | — | relL2 NaN／audio 4.06 | **video relL2 1.510e-2 / cos 0.9999229；audio 2.574e-2 / cos 0.99966996** |
| VRAM peak MiB | 23,795 | 25,176 | **24,827**（<28 GiB） |
| host avail min MiB | 27,445 | 27,392 | **27,344** |
| power peak W | 392 | 378 | **394**（avg 210.5） |
| core/mem °C | 63/64 | 57/54 | **60/56** |
| resets/oops/oom/zombies/healthy | 0→0 / 0 / 0 / 0 / 3→3 | 0→0 / 0 / 0 / 0 / 3→3 | **0→0 / 0→0 / 0→0 / 0→0 / 3→3** |
| wall s | 37.02 | 203.25 | **77.48** |

### 3.4 為什麼 MLP 12.9× 慢（warm route，P68PROF 數字）

- **rt=64行瓦片**（SLM cap 2,048 B/row → 131,072/2,048 = 64）→ 每個 chunk 128 tiles；每 tile 嘅 fc1/fc2 GEMM M=64、N/K 大（fc1 64×5,376×28,672；fc2 64×14,336×5,376）→ **oneDNN 每次 call 都重讀整份 int8 權重**（fc1 154.1 MB/tile → 98.4 GB/layer → 4,922 GB/forward；fc2 77.1 MB/tile → 49.2 GB/layer → 2,461 GB/forward；合計 148.0 GB/layer、7,398.8 GB/forward）。warm GEMM call 平均 fc2 0.192 ms（5,676.6/29,500）→ 讀 77 MB/0.192 ms ≈ 400 GB/s，接近 DRAM 頻寬上限 → **memory-bound（權重重讀）**。
- **prologue（17.29 s）同 epilogue（10.20 s）**：每 tile 一個 16,384-WI launch、SM 攏 131,072 B SLM（prologue）→ 器量細、launch 多（各 29,500 launches）→ 固定開銷 + 每 tile 完整重算 RMSNorm/AdaLN/ConvRot/quant（prologue，每 chunk 都要重生 `x`；epilogue 係 fast bf16in）。對比 dense 一次過 8,192 rows（ESIMD prologue + M=8192 GEMM）。
- **dense MLP（old）3,432.5 ms/step**：prologue（S rows）→ M=8192 fc1 GEMM → swiglu_convrot → M=8192 fc2 GEMM → gated_residual，每 chunk 一次大 GEMM（權重大致讀一次/chunk）。
- 所以 MLP-only 的 44.14 s vs dense 3.43 s = **+40.71 s/step（12.86×）**，幾近全部來自設計性 tiling／權重重讀（唔係 bug）；即使 PROFILE 有 ~0.1 s 級 print 開銷，主因唔係佢。

### 3.5 為何 latents vs anchor 係 1.5e-2（不是 bit-identical）

- 呢個係 fused MLP 同 dense MLP 的小數值差（Phase 79 tiny gate：MLP delta relL2 2.842e-4、最差層 1.72e-3；KV k 1.07e-3、v 2.07e-4；compact prologue double-sum rstd、p71 WG butterfly 次序等）在 50 層 propagated 後的累積結果；小的 consistent 誤差 × 50 層 = ~1.4e-2 量級，與觀察 1.51e-2 相符（cos 0.99992）。**本 run 冇開 `P10_FUSED_PARITY_GATE`**（同 p79 的 1-step cell）→ 冇 full-shape 每層 delta 數字可證；因此「parity 合格」在本階段只是「finite + cos 0.99992」，唔係 full-shape gate PASS。Phase 81 若要收割任何 fused 片段，需在 full shape 開 parity gate（或另做每 chunk relL2 check）確認。

---

## 4. 解釋與限制

1. **root cause 已定**：Phase-79 full-shape video NaN 來自 **fused-MLP 整合的 `w.delta + r0*HIDDEN` 越界**（`w.delta` 只有 `[R,hidden]`），唔係 KV fused（KV fused 嘅 `kf/vf` 寫入用 `row_offset` 正確、tiny gate PASS；KV 只係慢）。tiny gate 因 S==R==128 冇覆蓋 chunk>0，所以 PASS 但 full shape 爆。
2. **PHASE80 FIX 只改 `if (fused_mlp)` 分支**；default-off dense 路徑同 p79/p76 一致（source 未變）；fail-closed、event chain（wrapper 內部 `q.wait()` → gated_residual_p5 → chunk 下一次 submit；無跨 chunk 資料 hazard）、workspace bounds、SLM/WI 全部保留。修正後嘅 run：rc=0、GATE PASS、latents 全 finite。
3. **MLP-only 係「可行但冇用」**：正確性 OK（finite、cos 0.99992、audio cos 0.99967），但 **12.9× 慢**（MLP 44.14 s vs dense 3.43 s；forward 66.50 s vs 26.08 s）。依 Roadmap M1.2 止損線（fused MLP+KV 合計需 ≥1.2 s/step）→ **結案、不收割**；`P10_USE_FUSED_MLP`/`P10_USE_FUSED_KV` 保持 default 0。
4. **不是 cold JIT**：oneDNN primitive cache 只有 2 miss（warmup／M=44 首次），其後 29,500 fc2 calls 全 hit；first chunk 536 ms（cold）只佔一次。
5. **VRAM/host/power/temp 安全**：peak 24,827 MiB（<28 GiB）、host avail min 27,344 MiB、power 394 W、temps 60/56 °C；0 事故（resets 0→0、Oops/OOM/zombies 0、healthy 3）；單 process/queue/handle；1 個 gated run only。
6. **本次限制**：冇開 `P10_FUSED_PARITY_GATE`（所以冇 full-shape per-layer delta gate 數字；tiny gate 的 2.84e-4 係 p79 值、本 lib 未再跑 tiny gate——同一 p10 fused 路徑/same dit_perf_opt.cpp，只有整合改）；冇 8-step、冇額外 shape、冇 retry；P66_PROFILE=1/VERBOSE=1 有輕微 print/timer 開銷（~0.1 s 級，唔影響結論）；fc1 的 verbose GEMM line 在 p79/p80 code 缺係 pre-existing logging gap（fc1 時間由 gemm stage sum 推得）。
7. **工作樹**：`XPU_PORT_PHASE80.md`、`xpu/phase80/patches/{p80_p10_long_dit_mlp_delta_fix.patch,README.md}`、`samples/p80_fused_mlp_p10/`（logs、runs/p80_mlp_only_step1、tree、p80_summary.json）；**未 commit**；`/tmp/xuan-xpu-p79` 等未改。

---

## 5. 下一步（Phase 81 建議）

1. **M1.2 結案**：fused row-tile MLP 在 full p10 係 +40.7 s/step，fused KV 係 +128 s/step（p79）。**唔好再熱車呢個 rt=32/64 設計**；`P10_USE_FUSED_MLP`/`P10_USE_FUSED_KV` 保持 default 0。
2. **M1.2 重啟候選（若想做 MLP 加速）**：設計層面改：**唔用 row-tile**——保留 dense 的大 GEMM（M=8192）並只 fuse「epilogue」：例如 (a) dense prologue（ESIMD）→ oneDNN M=8192 fc1 GEMM → 一個 fused SwiGLU+ConvRot+quant kernel（8,192 rows×256 WI = 2M WI → 必須 Persistent WG/grid-stride，或分 tile 但每 tile 大 M）→ oneDNN M=8192 fc2 GEMM；(b) 或將 fc1+fc2 合成一個 large GEMM chunk（M=8192、K/N 大）減少權重重讀。同時**把 P10_FUSED_PARITY_GATE 在 full shape（only 1 layer 或 only chunk 0）做一次 relL2 確認**。
3. **KV 部分**：fused KV 的 rt=32 同樣係權重重讀（131.7 s vs 3.6 s）：要麼 redesign（KV 嘅 prologue+GEMM 用大 M，RoPE 一個大 chunk kernel），要麼就接受 dense KV（3.6 s）——即「KV fused」單獨唔值得。
4. **Roadmap M1.3（`P11_ATTN_MICRO=3` 記憶體瘦身）**：本階段冇動；建議用 workspace aliasing（MLP scratch 在 attention 時 idle）把 +1,704 MiB 降到 ~0–200 MiB，或 chunk=8192/4096 敏感度；下階段可做（dense path validated、不需 fused）。
5. **Roadmap M1.4（VAE profiling 55.37 s）**：未動；建議補 VAE 細部 profiling、ndhwc/reorder、dynamic tile + mux overlap。
6. **若仍要碰 fused MLP**：要 full-shape 每層 delta gate（開 P10_FUSED_PARITY_GATE=1；本 run 未有），並確認 1.51e-2 的來源是「累積的小差」而唔係残余 bug（可只跑 1 層 `P10_LAYER_ONLY` + gate 對比一下，但本階段規則唔准再做 GPU run）。

---

## 6. 交付物

- `XPU_PORT_PHASE80.md`（本報告）
- `xpu/phase80/patches/README.md`
- `xpu/phase80/patches/p80_p10_long_dit_mlp_delta_fix.patch`（`ef906d29…` → `66897467…`；88 行、2 hunks）
- `samples/p80_fused_mlp_p10/p80_summary.json`
- `samples/p80_fused_mlp_p10/logs/`：`build_p10_p80.log`、`run_p80_mlp_only_step1.log`（filtered non-P68PROF）、`p80_prof_summary.txt`、`p80_latent_cmp_vs_anchor.json`、`p80_latent_cmp_vs_p79_fused.json`
- `samples/p80_fused_mlp_p10/runs/p80_mlp_only_step1/`：`env_snapshot.txt`、`gate.log`、`run.log`（full，含 29,500 行 P68PROF）、`mon.log`、`host_mem.log`、`mon_summary.json`、`rc.txt`、`wall.txt`、`timings_dit.json`
- `samples/p80_fused_mlp_p10/tree/`：`p10_long_dit_p79.cpp`（before）、`p10_long_dit_p80.cpp`（after）、`p80_build_p10.sh`、`p80_run_cell.sh`、`p80_run_gate.sh`、`p80_launch.sh`、`p80_patch.py`、`p80_latent_cmp.py`
- B70 保留：`/tmp/xuan-xpu-p80`（`src_p80/` before、`src/` after、`build/libp10dit.so` 7e922657、`build/libp10dit_p79.so.bak` fbee47e1、`logs/build_p10_p80.log`、`runs/p80_mlp_only_step1/`（含 `out/final_latents.pt` 14 MB、sha256 bdcd1dcb…）、`p80_*.sh`、`p80_patch.py`、`p80_latent_cmp.py`）；`/tmp/xuan-xpu-p79`/`p78`/`p77`/`p76`/`p75` 未改。
- 未 commit；bot-2 原檔未改；未改 owner venv／`~/h3-intel`／系統套件／模型／容器；冇 reboot/poweroff；`/tmp/xuan-xpu-p80` 保留。
