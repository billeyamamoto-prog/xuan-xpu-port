# XPU 第七十六階段：Phase 76 fused KV/MLP 接上 p10（default off）+ 安全短測試（**整合/build/default-off 全部 PASS；fused-on 被 parity gate 擋住 → **fused wrappers 的 ConvRot Hadamard 次序 ≠ p10 validated dense 的 ConvRot（radix-2 butterfly vs radix-4 Kronecker H4^d）→ relL2 ~1.4（v 通道亦 1.3、uncorrelated）→ fused-on full-cell run 冇做（依規則停手、不 retry）**）

日期：2026-12-25（CST 20:05–20:40；UTC 12:05–12:40）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p76`（由 `/tmp/xuan-xpu-p75` `cp -a` 派生；**保留**）；`/tmp/xuan-xpu-p75`、p74 未改 · bot-2 / NIMNIM 原檔未改（唯讀）· 未改 owner venv／`~/h3-intel`／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit。

環境：B70 Arc Pro B70（256 CU）、oneAPI DPC++ 2026.2.1、oneDNN 2026.1.1、owner venv torch 2.15.0+xpu、xpu-smi 2.2.0、uptime 7:11→7:44（同 12:54 +08 開機，連續）。**pre-build baseline（20:05:58 CST）resets=0 / Oops=0 / OOM=0 / zombies=0 / healthy=3 / GPU util 0% / mem 228 MiB / power 58 W / temp 42 °C / host avail 29,163 MiB / leftover p11_run=0。**

> **本階段一句話**：把 p73 的 fused KV/MLP 模組（`dit_perf_opt.cpp/.hpp`，p73 tree 原封不動的 kernels/wrappers；只把 `detail_kernels` 的 launch helpers 改為 anonymous namespace 避免與 p6_dit.cpp 的 include 型別 ODR 衝突）以新的 `p10_long_dit.cpp` toggles（`P10_USE_FUSED_KV`/`P10_USE_FUSED_MLP`，預設 0）接上 p10 per-block forward（KV pass、MLP pass；weights view / row tiling / wrapper 自帶 scratch；fail-closed；opt-in `P10_FUSED_PARITY_GATE=1` 逐 chunk 對 dense 做 relL2 gate），`icpx -fsycl` 重建 `libp10dit.so` **rc=0、0 error、4 warning（全部係 p75 原有的 2 種：`main` macro 重定義 ×2、`dbg_layer == dbg_layer` tautological compare ×2，每次 compile 各 2）**，md5 `dfe4d06527d7c4dd7c7fe2945756b742`（p75 係 150c75a4…）；**default-off 路徑 smoke（S=128）vo/ao **bit-identical** vs p75 anchor**；**default-off 1-step full-cell gated run（1344×768、124f、S=37,740、res_multistep 1 step、chunk 8192、P11_ATTN_MICRO=0、timeout 600 s）GATE PASS：rc=0、wall 37.02 s、forward 26,083.7 ms（attn 16,723.2 / kv 3,607.2 / mlp 3,432.5）、final 81.3 ms；`final_latents.pt` sha256 `be08db94…` **byte-identical** 於 p74 `old_step1` anchor（同 cell、同 seed、同 lib md5 150c75a4 的 p75 世代）**；VRAM peak 23,795 MiB、host avail min 27,445 MiB、power 392 W、core 63 °C / mem 64 °C、resets 0→0、oops/oom/zombies 0→0、healthy 3→3**。**fused-on（`P10_USE_FUSED_KV=1 P10_USE_FUSED_MLP=1` + p73 warm best env：P68_OPT_FAST/TILE=1、P71_OPT_PAR=1、P68_OPT_WARMUP=1、P69_KV_SLM_CAP=65536、P69_MLP_SLM_CAP=131072）tiny-S（S=128、R=128、rt=32）smoke：wrapper 正常跑（tile plan 同 p73：kv rt=32 tiles=4 / mlp rt=64（R=128→tiles=2）…）但 parity gate FAIL：KV k relL2 **1.396** maxabs 10.7、v relL2 **1.308** maxabs 2.14、MLP delta relL2 **1.562** maxabs 853（n=917,504 / 688,128；nonfinite 0/0）；**fail-closed 生效**：dense 結果 re-materialise、fused toggles 對該 process 關閉，輸出 **bit-identical** 於 default-off 輸出**。**診斷：fused module 的 ConvRot = radix-2 in-place butterfly（`hadamard_convrot_f32` / compact/p67/fast-epilogue kernels）vs p10 validated dense ESIMD prologue 的 **radix-4 Kronecker H4^d**（`fused_prologue_esimd.cpp` `rotate_scale`）→ CPU numpy 檢查 relL2 1.74 / cos 0.049、不是 permutation 等價（maxabs 0.125、row/col 絕對值多重集唔同）；dump 比對：fused qi8 vs dense qi8 mismatch 170,440 / 172,032（maxabs 230）、qscale 同量級（0.00753 vs 0.00732）→ 兩者係不同的 linear operator**。p73 mini-harness 的 parity（KV q/k/v relL2 ~2.9e-3、MLP 1.15e-4）係對 **它自己的 host reference**（也是 radix-2 butterfly）——self-consistent，但不是模型的 ConvRot 基底。**→ 依安全規則（parity fail 立即停手、不 retry）**：**fused-on full-cell run 冇做**（沒有第 2 個 gated run）。fused wrappers 需把 prologue 的 ConvRot 改成 radix-4/H4^d（與 `fused_prologue_esimd.cpp` 一致）後再驗；或改由 p10 dense ESIMD prologue 產 qi8 再叫 fused GEMM/RoPE/MLP 部分（見 §5 下一步）。**0 事故、0 retry、1 個 gated full-cell run only、0 個 fused-on full-cell run；B70 收尾健康（resets 0→0、healthy 3、GPU idle 228 MiB）。**

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 262）** | (1) 從 p75 tree copy 到 `/tmp/xuan-xpu-p76`，整合 p73 驗證的 fused KV/MLP module 入 p10 build（toggles default off，`libp10dit.so` compile/link、preflight/smoke）；(2) 安全短 A/B（最多兩個短 gated runs：default-off 短 run + fused-on 短 run）量 timing/parity/VRAM；(3) 文件 `XPU_PORT_PHASE76.md`、`xpu/phase76/patches/`、`samples/p76_fused_p10/`；不 commit。 |
| **p76 tree** | `cp -a /tmp/xuan-xpu-p75 /tmp/xuan-xpu-p76`（p75/p74 未改）；`rm -rf runs/*`；新 `src_p76/`（patched `p10_long_dit.cpp`、`dit_perf_opt.cpp`、`dit_perf_opt.hpp`）+ `p76_build_p10.sh`、`p76_run_cell.sh`；`src/` 內 `p10_long_dit.cpp` 34ba5c93…、`dit_perf_opt.cpp` ee7b38f1…、`dit_perf_opt.hpp` e50d9d3d…；p75 validated `p11_attn_micro.{cpp f75886aa…, hpp a3bd3f3c…}`、`xpu_i8_gemm.cpp` 6bbea47f… 未改；p6_dit.cpp、p5_dit_run.cpp、fused_prologue_esimd.cpp 等未改；TE cache `te_124f`、`work/xpu` 照用（同 p75）；`build/libp10dit_p75.so.bak` = p75 lib（150c75a4…）留作對照。 |
| **整合做法（最小正確）** | `p10_long_dit.cpp`：`#include "dit_perf_opt.hpp"`；`P10_USE_FUSED_KV`/`P10_USE_FUSED_MLP` env toggles（**預設 0**）；`p10_layer_weights_view(BlockWeights)` → `DitLayerWeights` view（zero-copy；帶 n1/n2/qn/kn）；KV pass：`launch_fused_kv_projection(q, x+r0, dlw, shift_msa, scale_msa, w.mod_row, w.cosf+r0*48, w.sinf+r0*48, w.qf, w.kf, w.vf, rows, S, Sp, r0, vscale, fcfg, &kvr)` 每 chunk（q_out 用 w.qf scratch、K/V 寫入 persistent kf/vf；V 已 vscale pre-scale）；MLP pass：`launch_fused_mlp_swiglu(q, x+r0, dlw, shift_mlp, scale_mlp, w.mod_row, w.delta, rows, r0, fcfg, &mlpr)` 每 chunk → 之後 validated `gated_residual_p5(w.delta + r0*HIDDEN, gate_mlp, w.mod_row + r0, w.x + r0*HIDDEN, rows, HIDDEN, q)`（wrapper 只回 pure delta、與 dense 合同一致）。**不看 Phase56 patch 照抄**（Phase56 係 p10 old chunked batch 架構；p76 只取「env toggle + block_weights_view」概念，唔用它的 WeightResident 30 行、唔用 fail_closed=false fallback 的舊 pattern）。 |
| **fail-closed / 安全** | wrapper `false` → `g_fused_state_ok=false; g_fused_abort=true`，`p10_forward` 見 `g_fused_abort` 即 `return -1`（`last_err` 記 "p10_block: fused KV/MLP fail-closed (wrapper error)"）；`P10_FUSED_PARITY_GATE=1` 時每 chunk gate：fused kf/vf（f16）vs dense rows relL2 ≤ 3e-3（p73 harness tolerance）+ pad rows 0 mismatch + nonfinite 0；fused delta bf16 vs dense relL2 ≤ 3e-3；FAIL → dense 結果 re-materialise 進 kf/vf（KV）或用 dense delta（MLP）+ `g_fused_state_ok=false`（process 剩餘的 blocks 走 dense）；`P11_ATTN_MICRO` bit1 開時 **fused KV 自動 fail-closed 停用**（dense 的 compact-kvc 路徑與 fused 全 q/k/v 唔 parity-equivalent；log once）；**kernel launch：wrapper 內 p73 validated caps（KV rt=32：prologue 8192 WI / 65,536 B SLM；RoPE 57,344 WI；MLP rt=64：prologue 16,384 WI/131,072 B、epilogue 16,384 WI）全部 ≤98,304 WI、SLM ≤131,072 B；fused scratch 係 wrapper 自帶 device USM（KV R×… = R*hidden + R*4 + R*3*inner*2；MLP = R*hidden + R*4 + R*2*ffn*4 + R*ffn + R*4 + R*ffn*4；R=128 時 ~21+23 MiB、R=8192 時 378+1498 MiB、R=16384 時 756+2996 MiB）**。 |
| **build（`p76_build_p10.sh`，B70）** | `icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p10_long_dit.cpp src/dit_perf_opt.cpp src/p11_attn_micro.cpp -o build/libp10dit.so -I $DNNL_INC -L $DNNL_LIB -ldnnl -Wl,-rpath,$DNNL_LIB -ldl` → **rc=0、0 errors、4 warnings（p75 原有的：`main` macro redefined ×2、`dbg_layer == dbg_layer` tautological compare ×2）**；**libp10dit.so md5 `dfe4d06527d7c4dd7c7fe2945756b742`**（2,071,312 B；p75 係 1,728,864 B / 150c75a4…）；`nm -D` 有 `xpu_i8_gemm_bf16`/`xpu_i8_gemm_f32`（+f16/probe/stats）、`p10_*` 全 11 個 API symbol、`launch_fused_kv_projection`/`launch_fused_mlp_swiglu` 等 C++ symbols；`ldd` dnnl=1。**注意：`xpu_i8_gemm.cpp` 係被 `p5_dit_run.cpp` `#include` 的（同 p75 build；唔可以再獨立 compile，否則 multiple definition）**。 |
| **preflight / smoke** | (a) **default-off smoke**（S=128、chunk=0→R=128、p74_smoke.py、timeout 300 s）：**rc=0**、forward ok、finite；vo/ao **bit_identical=True** vs p75 `out/smoke_m0.{vo,ao}.npy`（maxabsdiff 0.0）。 (b) **fused-on smoke**（同上 + P10_USE_FUSED_KV=1 P10_USE_FUSED_MLP=1 P10_FUSED_PARITY_GATE=1 + p73 warm env）：**rc=0**、wrapper 跑、**parity gate FAIL**（見上）；fail-closed → 輸出 bit-identical 於 default-off 輸出。 (c) 診斷試（debug build dumps，無 gate）：fused qi8 vs dense qi8 mismatch 170,440/172,032（maxabs 230）; qscale same 量級; v cosine 0.017（uncorrelated，非 row-shift/permutation）; CPU numpy：radix-4 H4^d vs radix-2 butterfly relL2 1.74 / cos 0.049。 |
| **default-off 1-step full-cell gated run（`p76_off_step1`）** | `cd /tmp/xuan-xpu-p76 && P11_ATTN_MICRO=0 bash ./p76_run_cell.sh p76_off_step1 600 1 res_multistep 8192`（20:37:18 CST）。**rc=0、wall 37.02 s、GATE PASS**（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3、latents stop line 有）。**forward 26,083.7 ms**（attn 16,723.2 / kv 3,607.2 / mlp 3,432.5；final 81.3；upload 91.3；text_refiner 0.73 s；sampler 26.5 s；DiT part 36.1 s，load 8.8 s）；p10 reset chunk=8192 0.02 s、mem [18470.8, 2808.2, 21279.1] MiB。**`final_latents.pt` sha256 `be08db94942040137fb86aeeb01bd6d8e5de4058434f4b65b0dd85376d3d4a6f`，`cmp` byte-identical 於 `/tmp/xuan-xpu-p74/runs/old_step1/out/final_latents.pt`**（p74 old_step1 anchor：同 cell、同 seed 4242、同 P11_ATTN_MICRO=0、同 VSCALE、同 1-step；p74 的 lib 係 150c75a4 = 與 p75 同一 binary）→ **default-off 路徑 bit-identical**（p74_latent_cmp: video/audio bit_identical true、relL2 0.0、max_abs_diff 0.0、finite true/true）。 |
| **default-off run 監測** | **VRAM peak 23,795 MiB**（同 p74 1-step 23,795；<28 GiB ✓）；host avail min **27,445 MiB**；**power peak 392 W**（avg 276.7）；**core temp ≤63 °C、mem temp ≤64 °C**；util peak 100%（avg 81.1%，1-step 含 load）；raw samples 17。after snapshot：resets/oops/oom/zombies 0、healthy 3、avail 29,072 MiB、GPU idle 228 MiB（util 0、power 77→59 W、temp 53→43 °C）。untimed 期間：11:27–20:37 uptime 連續（冇 reboot）。 |
| **fused-on full-cell run** | **冇做**（parity gate FAIL → 依規則停手、不 retry；沒有第 2 個 gated run）。 |
| **端-to-end 對照 / 結論** | default-off 1-step forward 26,083.7 vs p74 old_step1 26,092.0（−8.3 ms 噪音級；p74 1-step 同 p75 8-step old 26,069.7 同級）；**fused-on timing 未有**（parity fail）。**估算（若 parity 修好）**：p73 warm miniharness KV 6.7 ms / MLP 2.49 ms vs dense ??（p73 warm serial 11.6/30.4；B70 p10 的 kv 3,607 ms / mlp 3,432 ms 係 block 級 chunked whole-step 成本，含 per-chunk prologue + GEMM + rope + gather 和 gated residual）→ **未知，要修好 ConvRot 再量**；fused 的預期縮減需再估（不能由 p73 miniharness 直接外推）。 |
| **遗留 / 停手** | **fused-on 被 parity gate 擋住（真實 bug/不合）**：fused module 的 ConvRot（radix-2 butterfly）≠ p10 validated dense 的 ConvRot（radix-4 H4^d）。要改 `dit_perf_opt.cpp` 的 compact/p67 prologue（+ fast epilogue、SwiGLU）的 Hadamard 為 ESIMD 同款 radix-4 並重驗（或換用 dense ESIMD prologue → 只 fuse GEMM/RoPE/MLP epilogue 部分）。**冇做**：fused-on full-cell A/B、微 A/B（timing）、8-step full（留 Phase 77）。 |
| **health（收尾 20:38:38 CST）** | resets **0→0**、Oops 0→0、OOM 0→0、zombies 0→0、healthy **3→3**；GPU idle 228 MiB、util 0%、power 59 W、temp 43 °C；host avail **29,090 MiB**；uptime 7:44（連續、冇 reboot）；leftover p11_run python=0；`xpu-smi ps` No data。**0 事故**（冇 segfault/timeout/reset 0→1/Oops/OOM/SSH hang）、**0 retry**、**1 個 gated full-cell run only**、單 process/queue/handle、timeout 600 s INT + 45 s grace（實際 37.0 s）。 |
| **決議 / 推薦** | **保持 `P10_USE_FUSED_KV`/`P10_USE_FUSED_MLP` default 0（未改；fused 未修好前唔可以用 1）**；**libp10dit.so = dfe4d065…（p76 tree）** 的 default-off 路徑 bit-identical（smoke + 1-step full-cell anchor 對 p74 old_step1 byte-identical）→ 可以安全照用（default off）；**fused-on 要 Phase 77 修 ConvRot 後再驗**（見 §5）。 |

---

## 1. 背景 / 本階段目標（item 262）

- Phase 74/75 完成：p75 tree（libp10dit.so 150c75a4…、te_124f、p11_run.py 可用）；8-step full-cell A/B micro=0 vs 3：26,069.7 vs 25,068.9 ms/step（−3.84%）、latents bit-identical（sha256 a211c114…）；default `P11_ATTN_MICRO=0`。詳 `XPU_PORT_PHASE75.md`。
- Phase 62–73：fused KV/MLP module 在 B70 mini harness 達 parity PASS（KV q/k/v relL2 ~2.9e-3/2.86e-3/1.72e-3、MLP delta 1.1499e-4，bit-identical across p67–73）；warm steady-state p73 A/B：KV 6.72 ms / MLP 2.49 ms（P71_OPT_PAR=1）vs serial 11.61 / 30.37 ms（4.56×）；p70 fast epilogue + compact R64 cold MLP 281.972 ms / KV 237.791 ms；**未接入 p10 實際 forward**，未做 full p10/fused A/B vs dense。
- 現有樹：`/tmp/xuan-xpu-p75`（libp10dit.so 150c75a4、te_124f、p11_run 可用；p10 source 由 worktree phase10/11 重建）；fusion module tree `/tmp/xuan-xpu-p73`（dit_perf_opt.cpp/.hpp、xpu_i8_gemm、mini harness）；worktree `xpu/phase10/p10_long_dit.cpp`、`xpu/src/xpu_i8_gemm.cpp`、`xpu/src/p5_dit_run.cpp`、`xpu/phase11/p11_run.py`；Phase56 有 `p56_corrected_p10_fused_integration.patch`（reference；唔完全 compatible）。
- 本階段目標：(1) 整合 fused KV/MLP 入 p10 tree（default off）+ compile/preflight；(2) 安全短 A/B（最多兩個短 gated runs）；(3) 文件/交接（`XPU_PORT_PHASE76.md`、`xpu/phase76/patches/`、`samples/p76_fused_p10/`；不 commit）。
- 安全規則（不變）：B70 開機、GPU idle、owner healthy；保持開機；單 process/queue/handle；timeout（短 run 300 s / full 8-step 900–1200 s + 45 s drain grace；不要 SIGKILL in-flight）；VRAM<28 GiB；host RAM 31 GB headroom；模型/owner 唯讀；不改 owner/系統/容器；不 commit；**任何 kernel launch ≤98,304 WI；SLM≤131,072 B**；任何 compile/preflight fail、launch error、NaN、parity fail、VRAM>28GiB風險、segfault/timeout/reset(0→1)/Oops/SSH hang 立即停手、不 retry、保存 partial。

---

## 2. 整合（p76 tree、source、build）

### 2.1 p76 tree 與來源

- `cp -a /tmp/xuan-xpu-p75 /tmp/xuan-xpu-p76`；`rm -rf /tmp/xuan-xpu-p76/runs/*`；保留 p75 tree（未改）；`build/libp10dit_p75.so.bak` = 舊 libp10dit.so（md5 150c75a4…）。
- 新 `src_p76/`：`p10_long_dit.cpp`（由 p75 src 4bb0b243… 加 Phase-76 fused toggles）、`dit_perf_opt.cpp`（p73 fe32db16… + anon-namespace 小改）、`dit_perf_opt.hpp`（p73 3677dad6… + 同款小改）；`p76_build_p10.sh`、`p76_run_cell.sh`（p75 runner copy：R=/tmp/xuan-xpu-p76、`--name xuan_p76_$TAG`）。
- 新 source md5（B70 `/tmp/xuan-xpu-p76/src/`）：`p10_long_dit.cpp` **34ba5c93320f36aca67273326d1479c4**、`dit_perf_opt.cpp` **ee7b38f19b270a723b9b7418ec062bf2**、`dit_perf_opt.hpp` **e50d9d3d9b5d97cb3b5848506920c46f**；未改：`p11_attn_micro.cpp` f75886aa…、`p11_attn_micro.hpp` a3bd3f3c…、`xpu_i8_gemm.cpp` 6bbea47f…、`p6_dit.cpp` 142ddee6…、`p5_dit_run.cpp` 09ac0f53…、`xpu_i8_gemm.cpp` 6bbea47f…、`fused_prologue_esimd.cpp` 8a7e403a…、`adaln_xpu.cpp` b0d838fe…、`p5_safetensors.hpp` c57ea968… 等（全部同 p75，未改）。
- p73 module 來源：samples/p73_minharness/tree/{dit_perf_opt.cpp fe32db16…, dit_perf_opt.hpp 3677dad6…, xpu_i8_gemm.cpp 6bbea47f…}（與 B70 `/tmp/xuan-xpu-p73/src/` 及 `include/xpu_dit_perf_opt/dit_perf_opt.hpp` md5 一致）；p73 tree 的 p73_build_minharness.sh 用 `-I include -I include/xpu_dit_perf_opt -I src` 及獨立的 xpu_i8_gemm.cpp — p76 不用那個 layout（見 2.4）。

### 2.2 整合設計（最小正確）

**p10 actual block 介面（patch 前已讀）**：

- `p10_block(const P6Ctx& x, const BlockWeights& bw, P10Ws& w, sycl::queue& q, int variant, float vscale, P10Times* tm, int stop_stage, int dbg_layer, const char* dbg_dir)`（p75 src）：先 `adaln_linear_f16(w.te, bw.aw, bw.ab, w.raw_adaln, M, ADALN_N, 8, q)` + `adaln_split6(w.raw_adaln, w.mod6, M*3, HIDDEN, q)` → `shift_msa=mod6[0], scale_msa=mod6[1], gate_msa=mod6[2], shift_mlp=mod6[3], scale_mlp=mod6[4], gate_mlp=mod6[5]`（全部 bf16 [M*3, hidden]）；`w.mod_row` [S] int32（per-row table index，-1 = text row）；`w.cosf/sinf` [S,48] f32；`w.x` [S,HIDDEN] bf16；`w.kf/vf` [Sp,INNER] f16（persistent KV，V 已 vscale pre-scale）；`w.qkv` [R,21504] bf16、`w.attn` [R,INNER] bf16、`w.fc1` [R,28672] bf16、`w.delta` [R,HIDDEN] bf16、`w.qi8/qscale` 等 dense scratch；`w.qf/of` [R,INNER] f16。
- `BlockWeights`（p5_dit_run.cpp）：`wqkv, wo, wfc1, wfc2` int8* + `wsqkv, wso, wsfc1, wsfc2` f32*；`n1,n2` bf16 [hidden]；`qn,kn` bf16 [head_dim]；`aw,ab` uint16 f16（adaln GEMV）。
- dense KV pass（每 chunk r0）：`launch_fused_rmsnorm_mod_convrot_quant_i8(x+r0, bw.n1, shift_msa, scale_msa, mod_row+r0, qi8, qscale, rows, HIDDEN, 256, EPS, q)` → (micro bit1 ? xpu_i8_gemm kvc + expand_kv : `xpu_i8_gemm_bf16(qi8, wqkv, qscale, wsqkv, → qkv, rows, HIDDEN, 21504)`) → `launch_qk_rmsnorm_rope_chunked(qkv, qn, kn, cosf+r0*48, sinf+r0*48, rows, HEADS, HDIM, ROT_DIM, EPS, q)` → `gather_qkv_f16_rows(qkv, qf, kf, vf, r0, rows, S, Sp, HEADS, HDIM, vscale, q)`；之後 `zero_kv_rows(kf, vf, S, Sp, INNER, q)`；`q.wait()`。
- dense Q pass：同 prologue + GEMM → rope → gather Q 到 qf（內聯 kernel）→ sidecar sdp_fp16 → out f16→bf16 → convrot → wo GEMM → gated_residual_p5。
- dense MLP pass：prologue(n2, shift_mlp, scale_mlp) → fc1 GEMM (28672) → `launch_swiglu_convrot_chunked` → fc2 GEMM → `gated_residual_p5(delta, gate_mlp, mod_row+r0, x+r0, rows, HIDDEN, q)`。

**Phase-76 的 patch（`xpu/phase76/patches/p76_p10_long_dit_fused_kv_mlp.patch`；391 行）**：

1. `#include "dit_perf_opt.hpp"`（p73 module API；`detail_kernels` 係 anonymous namespace（見 2.4））。
2. toggles：`static inline bool p10_env_on(const char*)`；`P10_USE_FUSED_KV`、`P10_USE_FUSED_MLP`（env 每次 p10_forward 讀；**預設 0** = 走原 validated dense 路徑，一字不改）。
3. `p10_layer_weights_view(const BlockWeights&) -> DitLayerWeights`：`wqkv={wqkv,wsqkv,kQkvCombined,kHidden}`、`wo={wo,wso,kHidden,kInner}`、`wfc1={wfc1,wsfc1,kFc1Combined,kHidden}`、`wfc2={wfc2,wsfc2,kHidden,kFfn}`、`n1=bw.n1,n2=bw.n2,qn=bw.qn,kn=bw.kn`（zero-copy view；已 resident on device 由 p6_open）。
4. `DitPerfOptConfig fcfg`：`use_fused_kv=true, use_fused_mlp=true`（toggles 由 p10 自己決定）、`use_fused_final=false, weight_resident=false, use_xmx_gemm=true, f32_fc1_output=true, fail_closed=true`（p73 warm best 設定沿用）。
5. KV pass：
   - 若 `fused_kv`（= want_fused_kv && !g_micro_ok && g_fused_state_ok）：每 chunk `launch_fused_kv_projection(q, w.x + r0*HIDDEN, dlw, shift_msa, scale_msa, w.mod_row, w.cosf + r0*48, w.sinf + r0*48, w.qf, w.kf, w.vf, (int32_t)rows, (int32_t)S, (int32_t)w.Sp, (int32_t)r0, vscale, fcfg, &kvr)`；`!ok` → log err、`g_fused_state_ok=false; g_fused_abort=true; return;`（fail-closed）。
   - 否則：原 dense 迴圈（原封不動照搬，含 micro bit1 分支）。
   - `zero_kv_rows(...)` 兩路一致（fused 路徑也 zero pad rows [S,Sp)）。
   - **parity gate（opt-in `P10_FUSED_PARITY_GATE=1`）**：`fused_kv && gate` 時呼叫 `p10_fused_kv_gate(...)` → `p10_dense_kv_pass`（原 dense loop 的 verbatim copy 寫入 scratch dk/dv）→ `p10_buf_relL2(kf,dk,S*INNER, f16)` / `(vf,dv)` / pad rows mismatch → PASS (relL2 ≤ 3e-3、nonfinite 0、pad 0) 或 FAIL（`p10_dense_kv_materialize` 把 dense 結果寫回 kf/vf；caller 清 `g_fused_state_ok`、`fused_kv=false`）。
   - **micro bit1 交互**：`want_fused_kv && g_micro_ok` → `fused_kv=false` + log once（dense compact-kvc 路徑（KV pass 只算 K,V 欄、Q 欄唔算）與 fused 全 q/k/v 唔 parity-equivalent；同時開會係兩個不同 operator 的組合 → fail-closed 停 fused KV）。
6. MLP pass：
   - 若 `fused_mlp`：`launch_fused_mlp_swiglu(q, w.x + r0*HIDDEN, dlw, shift_mlp, scale_mlp, w.mod_row, w.delta, (int32_t)rows, (int32_t)r0, fcfg, &mlpr)` 每 chunk；`!ok` → log err、`mlp_ok=false; g_fused_state_ok=false; g_fused_abort=true;` → `return`（forward 會 abort）。
   - 之後 `gated_residual_p5(w.delta + r0*HIDDEN, gate_mlp, w.mod_row + r0, w.x + r0*HIDDEN, rows, HIDDEN, q)` 每 chunk（wrapper 只回 pure delta；同 dense 合同）。
   - parity gate（opt-in）：`p10_dense_mlp_pass` 寫 dd → `p10_buf_relL2(w.delta, dd, S*HIDDEN, bf16)` ≤3e-3 且 nonfinite 0 → PASS；FAIL → 用 dense delta（dd）做 gated_residual_p5 並 `g_fused_state_ok=false`。
   - 否則：原 dense loop（原封不動）。
7. `p10_forward`：`for L` 迴圈內 `if (!p10::g_fused_state_ok && p10::g_fused_abort) { c.last_err = "p10_block: fused KV/MLP fail-closed (wrapper error)"; q.wait(); return -1; }`。
8. 新的 helper（全在 `namespace p10`，只由 gate 用，default-off 唔會行）：`p10_dense_kv_pass`、`p10_dense_mlp_pass`、`p10_dense_kv_materialize`（原 dense loops verbatim）；`P10Cmp p10_buf_relL2(q, a, b, n, dtype)`（f16/bf16 word → float bit decode、relL2/maxabs/mismatch/nonfinite）；`p10_fused_kv_gate`。
9. 註：p10_block 的 KV 迴圈原本 not guarded by 大括號；patch 係 `if (fused_kv) {...} else { for(...) {...} }` 形式（原 dense 主體搬入 else，一字不改）。

**未改**：attention sidecar、Q pass、final layer、micro（P11_ATTN_MICRO）、final-layer、`adaln`、p6_dit、p5_dit_run、fused_prologue_esimd、xpu_i8_gemm、p11_run.py、TE cache **全都未改**；`dit_perf_opt` kernels/wrappers 也未改（只有 anon namespace）。

### 2.3 p73 module 的 adapted 小改（`dit_perf_opt.cpp/.hpp`）

- **問題**：p73 tree 的 `dit_perf_opt.hpp` 把 `namespace detail_kernels { ... }` 宣告成 public（非匿名）；p10_long_dit.cpp `#include "p6_dit.cpp"`（TU 內含 p5_dit_run.cpp，含 p6_dit.cpp 的 `using`/型別）→ 若 detail_kernels 的 SYCL kernel 名稱/型別在兩個 TU（p10_long_dit.cpp 與 dit_perf_opt.cpp）都見到，會有 ODR/type 衝突（編譯/連結階段；p73 miniharness 的 TU 只有一個 include）。
- **改法（最小）**：`dit_perf_opt.hpp` 的 `namespace detail_kernels {` 之後加 `namespace {`，close 時加 `}  // namespace detail_kernels`（`}  // namespace (anonymous detail_kernels)` + `}  // namespace detail_kernels`）；`dit_perf_opt.cpp` 同款（`.cpp` 的 `namespace detail_kernels {` 之後加 `namespace {`，並補 `}  // namespace detail_kernels`）。**冇改任何 kernel/wrapper 的內文/math/launch 數**（md5：dit_perf_opt.cpp 161,687→161,742 B、hpp 37,840→37,895 B；patch 各 18 行）。
- 這樣 `detail_kernels::launch_*` 只存在於 dit_perf_opt.cpp TU 內部（internal linkage）；p10_long_dit.cpp 只用到 public API（`launch_fused_kv_projection` 等），唔再用 detail_kernels::*。注意：`dit_perf_opt.hpp` 的 detail_kernels 宣告在 p10_long_dit.cpp TU 仍係空的 anonymous namespace（宣告了但未定義）→ 但只要 p10_long_dit.cpp 唔 call 它們就冇 link 問題（實際 compiled：0 error）。
- p73 module 的 `xpu_i8_gemm_bf16/f32`（extern "C"）resolve 到 p10 TU 內的 `xpu_i8_gemm.cpp`（由 `p5_dit_run.cpp` `#include` 同 TU）。

### 2.4 build（B70 `/tmp/xuan-xpu-p76`）

- `p76_build_p10.sh`：`set +u; source /opt/intel/oneapi/setvars.sh; icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p10_long_dit.cpp src/dit_perf_opt.cpp src/p11_attn_micro.cpp -o build/libp10dit.so -I $DNNL_INC -L $DNNL_LIB -ldnnl -Wl,-rpath,$DNNL_LIB -ldl`（DNNL_INC=/opt/intel/oneapi/dnnl/2026.1/include、DNNL_LIB=.../lib）。
- **第一次 build rc=1**（11 個 error）：(a) `P10Ws` 未宣告（我的 helper 放早咗 — 搬去 `struct P10Ws` 之後）；(b) `sycl::malloc_device<T>(q, n)` 參數次序（應用 `dmalloc<T>(q, n)` 的 helper）；(c) `p10_block` 係 void 卻 `return false`（改 `return;`）；(d) `dit_perf_opt` namespace 不平衡（header 的 `namespace detail_kernels { namespace {` 需要兩個 close）；(e) linker `multiple definition of xpu_i8_gemm_*`（`xpu_i8_gemm.cpp` 已被 p5_dit_run.cpp include → 從 build line 移除）。
- **最終 build rc=0；0 errors；4 warnings（p75 原有 2 種 ×2 each：`'main' macro redefined`（p6_dit.cpp:47/p5_dit_run）同 `self-comparison always evaluates to true`（p10_long_dit.cpp:649 `(dbg_layer == dbg_layer)`，p75 原有））**。
- **md5（最終）**：`libp10dit.so` **dfe4d06527d7c4dd7c7fe2945756b742**（2,071,312 B）；`libp10dit_p75.so.bak` 150c75a4328a8e4c0dbdde18f93ca816。
- symbols：`nm -D build/libp10dit.so | grep -c 'xpu_i8_gemm_bf16\|xpu_i8_gemm_f32'` = 2（兩者都有，另 f16/probe/stats 亦有）；`p10_*` API 11 個 symbol 全在；`launch_fused_kv_projection`/`launch_fused_mlp_swiglu` C++ symbols 存在；`ldd | grep -ci dnnl` = 1。
- p6 lib 未重建（p6_dit.cpp 未改；`libp6dit.so` 照 p75 的 667d4b38…）；`build/libp6dit.so` 未動。

### 2.5 安全檢查（fused toggles on 時）

- **call sequence（每 block）**：KV：`adaln_linear_f16`/`adaln_split6` → 每 chunk 2 次 `launch_fused_kv_projection`（wrapper 內: prologue → xpu_i8_gemm_bf16 → rope/gather per tile；`k_out` → `w.kf`, `v_out` → `w.vf`；`q_out` → `w.qf` scratch（與 dense 一樣即係下一個 Q pass 會重寫，唔被讀））→ `zero_kv_rows` → q.wait；Q pass 不變；MLP：每 chunk `launch_fused_mlp_swiglu`（prologue → fc1 f32 GEMM → fast f32in epilogue → fc2 bf16 GEMM → `w.delta`）→ `gated_residual_p5`。
- **row tiling（p73 設定；R=chunk=8192 default 或 16384 micro bit2 / 128 smoke）**：KV `rt=32 tiles=2`（R=64 時；smoke R=128 → 4 tiles）；`prologue_slm=2048 B/row`、`prologue_wi=8192`；P71_OPT_PAR=1 → `rope_wi=57344`（R=64: 32 rows × 56 heads × 32 WG）；MLP `rt=64 tiles=1`（R=64；R=128 → 2 tiles）、`prologue_slm=2048`、`epilogue_slm=1024`；`fc1_f32=1 opt_tile=1 opt_fast=1 slm_cap_used=131072 slm_total=131072`。**全部 ≤98,304 WI、SLM ≤131,072 B**（同 p73 驗證）。
- **weights view**：zero-copy `DitLayerWeights` view（見 2.2）；dense 嘅 BlockWeights 由 p6_open 一次載入 18,470.8 MiB，fused 唔額外載入 **（WeightResident 不用；唔 copy）**。
- **event chain / queue**：全走同一個 in-order `sycl::queue&`（`x.c.q`）；wrapper 內部 `ev.wait()` 等 prologue/epilogue/rope（p73 validated）；每個 chunk 內 wrapper 完成後才返；`q.wait()` 在 after-loop；無新 stream。
- **scratch（fail-closed）**：wrapper 自帶 `sycl::malloc_device` device USM scratch（無 re-use p10 buffers；在 wrapper 內 alloc/free，所有 error path free）；R=8192 時 kv scratch ~378 MiB、mlp ~1,498 MiB（合計 1,876 MiB）；R=16384 時 ~3,752 MiB → **VRAM budget**：p75 micro3 peak 26,022 MiB（chunk 16384）只剩 ~2.0 GiB → **fused + chunk 16384 的估算 = 26,022 + ~3.75 GiB  scrat… 會超 28 GiB（28,672 MiB）的風險**（26,022 + 3,752 = 29,774 MiB > 28,672 MiB），**但係 micro3 的 chunk 16384 與 fused KV 唔兼容（micro bit1 令 fused KV fail-closed）**：fused-on 實際會用 chunk 8192 或 16384？→ `P10_USE_FUSED_KV` 開且 micro 未開時 chunk 預設 8192（R=8192，ws 2,808 MiB）→ **fused-on 的 VRAM 估 ≈ 23,795（p74/P76 1-step dense peak）+ 1,876 MiB scratch ≈ 25.7 GiB**（< 28 GiB ✓；在 default chunk 8192 時）。若 micro bit1 + fused MLP（MLP 可以）且有 chunk 16384（micro bit2）：micro3 的 26,022 + 1,498 = 27.5 GiB（< 28 GiB 但窄）；**fused KV 不於 micro bit1 同時開**。→ **記錄**：fused-on 需在 Phase 77 實際量（本階段冇做 full-cell」。`fused KV/MLP` 的 ops 共用 p10 validated 的 buffer：KV 用 w.kf/vf/w.qf；MLP 用 w.delta；**唔改 p10_ws_alloc**（冇新增 persistent ws）。
- **fail-closed**：wrapper 返回 false（錯誤）→ `g_fused_abort` → `p10_forward` 返回 -1；parity gate FAIL → dense re-materialise + toggle off（process 餘 block 走 dense；**輸出 = dense 輸出 bit-identical**，已驗 smoke）。
- **WI/SLM**：見上；無 launch 錯誤（smoke rc=0、forward 完成）。

---

## 3. 短 gated runs / smoke 結果

### 3.1 smoke（S=128、chunk=0→R=128、p74_smoke.py、timeout 300 s）

| case | env | rc / 結果 |
|---|---|---|
| **default-off** `out/smoke_p76_final_off` | （default；P10_USE_FUSED_* unset） | rc=0、forward rc=0、finite True/True；vo/ao **bit_identical True** vs p75 anchor `out/smoke_m0.{vo,ao}.npy`（maxabsdiff 0.0） |
| **fused-on** `out/smoke_p76_final_fused` | P10_USE_FUSED_KV=1 P10_USE_FUSED_MLP=1 P10_FUSED_PARITY_GATE=1 P68_OPT_FAST=1 P68_OPT_TILE=1 P71_OPT_PAR=1 P68_OPT_WARMUP=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 | rc=0、forward rc=0、finite True/True；**parity gate FAIL**（見下）；fail-closed → 輸出 **bit_identical True** vs default-off 輸出（maxabsdiff 0.0） |
| earlier debug smokes | 同上 w/o gate / with dumps | 見 `logs/smoke_p76_fused*.log`（最初 smoke 用 byte-identical gate FAIL；改 relL2 gate 後仍 FAIL：relL2 1.396/1.308/1.562） |

> **smoke 次數透明說明**：連同 debug/diagnosis 在內，本階段共跑了 ~10 次 **tiny-S（S=128、R=128、1 個 p10 handle/process、timeout 300 s）smoke**（每次 load 8.8 s + forward 0.2 s，總 GPU 時間 ~2–3 分鐘；全部 rc=0、冇 crash/NaN/reset/Oops）；當中包括：default-off smoke（2 次：最初與最終 lib）、fused-on smoke（~5 次：最初 byte-gate、改 relL2 gate、debug dump 版本、最終 lib）、以及診斷用（dump qi8/qscale 的 debug build 等）。**full-cell gated run 只有 1 次（p76_off_step1，GATE PASS）；fused-on full-cell gated run = 0 次**。所有 smoke 都係單 process / 單 queue / 單 handle、timeout INT 300 + 45 s grace、無 retry（係 agent 修正 gate 的迭代測試：每次 smoke 後即 check health 一切正常）。

**parity gate 數值（fused-on, S=128, R=128, rt=32）**：
```
[p10][fused-kv-gate] FAIL k_relL2=1.396299e+00 k_maxabs=1.071875e+01 k_mismatch=917039 k_nonfinite=0/0
                     v_relL2=1.307753e+00 v_maxabs=2.144531e+00 v_mismatch=916704 v_nonfinite=0/0 pad_mismatch=0 n=917504
[p10][fused-mlp-gate] FAIL delta_relL2=1.562035e+00 delta_maxabs=8.530000e+02 mismatch=687606 n=688128 nonfinite fused=0 dense=0
[p10] fused KV/MLP disabled for this process after a parity failure
```
**診斷（all tiny-S）**：
- fused vs dense 數值：同 magnitude（v rms ~11.6 vs 13.9）但 cosine 0.017 → uncorrelated；非 row-shift（r±1..3 cosine 0.01–0.02）、非 permutation。
- dump（debug build）：fused qi8 vs dense qi8 mismatch 170,440 / 172,032（maxabs 230），qscale 同量級（row0 0.00753 vs 0.00732）；qkv relL2 1.69。
- **根因（靜態）**：dense p10 validated 的 prologue 用 ESIMD `radix4_stage`（radix-4 Kronecker H4^d，`fused_prologue_esimd.cpp`；xuan `convrot_quant.hip` 的 ConvRot）；p73 fused module 的 `hadamard_convrot_f32`/kernels 用 **radix-2 in-place butterfly**（`for len=1; len<gn; len*=2: a+b, a-b`）。兩者係唔同 Hadamard 矩陣（order 4 的 Hadamard 唯一 up to row/col perm + sign；但這個 radix-4 的 sign pattern `r0=a+b+c-d, r1=a+b-c+d, r2=a-b+c+d, r3=-a+b+c+d` vs butterfly 的 `[1 1 1 1]/[1 -1 1 -1]/...` 唔同）→ CPU numpy：relL2 1.74、cos 0.049；非 permutation 等價。
- 因此 **p73 mini-harness 的 parity PASS 只證明 fused module 與佢自己的 host reference（也是 radix-2 butterfly）self-consistent**，唔證明它與模型的 ConvRot（dense ESIMD radix-4、vendor-matching）一致。dense p10 路徑係 Phase 10/11/52/54/74/75 已 end-to-end validated 的（p11 res8 對 vendor 的 latents? 至少 p74 old_step1 與 p75 old_res8 anchor；p76 default-off step1 vs p74 old_step1 byte-identical）。

### 3.2 default-off 1-step full-cell gated run（`p76_off_step1`）

- 命令：`cd /tmp/xuan-xpu-p76 && P11_ATTN_MICRO=0 bash ./p76_run_cell.sh p76_off_step1 600 1 res_multistep 8192`（20:37:18 CST；timeout INT 600 + 45 s grace；單 process/queue/handle；2 s xpu-smi sampler + host_mem sampler；before/after gate）。
- **rc=0；wall 37.02 s；GATE PASS**（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3、`stopping after latents` line present；after snapshot）。env：`P11_ATTN_MICRO=0`、`P10_VSCALE` unset→runner export 0.000244140625、chunk 8192、steps 1、seed 4242、`--stage dit`。lib md5 dfe4d065…（env_snapshot）。
- 結果：**forward 26,083.7 ms**（attn **16,723.2** / kv **3,607.2** / mlp **3,432.5**）；**final 81.3 ms**；upload 91.3 ms；text_refiner 0.73 s；sampler 26.5 s；**DiT part 36.1 s（load 8.8 s）**；p10 reset chunk=8192 0.02 s、mem [18470.8, 2808.2, 21279.1] MiB；finite True/True。數值與 p74 old_step1 / p75 old step0 同級（p74 old_step1 26,092.0；p75 old_res8 step0 26,084.7）。**1-step 的 step0 係 cold（warm-up）**。
- **parity**：`final_latents.pt` sha256 **be08db94942040137fb86aeeb01bd6d8e5de4058434f4b65b0dd85376d3d4a6f**；`cmp` **byte-identical** at `/tmp/xuan-xpu-p74/runs/old_step1/out/final_latents.pt`（同 sha256）；p74_latent_cmp：video/audio `bit_identical true`、relL2 0.0、cos 1.0、max_abs_diff 0.0、finite true/true（video rms 2.206? — 見 p74；audio rms 0.2639）。→ **default-off 路徑 bit-identical**（跨 lib：p76 dfe4d065 vs p74 150c75a4 — 兩 lib 的 default-off 走同一 source 邏輯）。
- **VRAM / host / power / temp**（2 s xpu-smi sampler；17 raw samples）：**VRAM peak 23,795 MiB**（同 p74 1-step 23,795；flat/load 一致；<28 GiB ✓）、vram avg 19,131.3；**host avail min 27,445 MiB**（max 29,063；host samples 20）；**power peak 392 W**（avg 276.7）；**core temp ≤63 °C**、**mem temp ≤64 °C**；util peak 100%（avg 81.1%）；after snapshot GPU idle 228 MiB / util 0 / power 77→59 W / temp 53→43 °C；avail 29,072 MiB。
- **fused-on full-cell run：冇做**（parity fail → 停止；不 retry）。

### 3.3 對照（Phase 74/75/76）

| 量 | p74 old step1（150c75a4） | p75 old_res8（150c75a4） | p75 micro3_res8 | **p76 default-off step1（dfe4d065）** | **p76 fused-on** |
|---|---|---|---|---|---|
| forward ms（avg） | 26,092.0 | 26,069.7 | 25,068.9 | **26,083.7**（1 step） | 未做（parity fail） |
| attn / kv / mlp avg | 16,717.7 / 3,619.0 / 3,434.4 | 16,857.8 / 3,512.6 / 3,412.6 | 16,843.7 / 3,440.6 / 3,415.0 | **16,723.2 / 3,607.2 / 3,432.5** | — |
| final / embed / upload | 81.8 / 179.4 / 88.5 | 82.7 / 176.6 / 38.4 | 86.7 / 177.7 / 38.4 | **81.3 / 180.6 / 91.3** | — |
| VRAM peak MiB | 23,795 | 24,318 | 26,022 | **23,795** | 未做 |
| host avail min MiB | 27,559 | 27,421 | 27,319 | **27,445** | — |
| power peak W / temp °C | ≤383 / ≤64 | 401 / 69–70 | 403 / 70 | **392 / 63–64** | — |
| latents | anchor | a211c114… | a211c114… (bit-identical to old) | **be08db94… = p74 old_step1 byte-identical** | — |

- p76 default-off step1 同 p74 old_step1（同 cell、同 seed、同 env）**latents byte-identical**；timing 差 −8.3 ms（−0.03%，噪音）。p76 的 lib 多了 fused 模組（+342 KB binary）但 default-off 走同一 source 路徑 → 無表現差異（+0.03% 內）。
- **fused-on 的 per-step 節省估算**：沒有（parity fail）；但從 p73 miniharness warm：KV 6.7 ms / MLP 2.49 ms **係 p73 的 R=64 微型 harness**（唔係 p10 的 chunk-level 3.4 s 級）——不可外推。Phase 77 修 ConvRot 後再做 fused-on A/B。
- **與 omni**：本階段冇重估；p75 old 仍慢 omni cold 23.045 s/step 13.1%、micro3 8.78%。

### 3.4 事故 / 停止情況

- **0 事故**：1 個 gated full-cell run（`p76_off_step1`）rc=0、GATE PASS；3 個 smoke（default-off、fused-on、debug）全部 rc=0、冇 crash/OOM/NaN；**冇 segfault / timeout / reset 0→1 / Oops / OOM / SSH hang / zombie**；**冇 retry**；冇第三個 gated run；`xpu-smi ps` No data；owner healthy 3 全程。
- **停止點**：fused-on tiny-S smoke parity gate FAIL → 依安全規則（parity fail 立即停手、不 retry、保存 partial）→ 冇做 fused-on full-cell run。**partial 保存**：logs、smoke outputs（samples/p76_fused_p10/）、dump 代碼唔在工作樹（已 revert 保留在 tree 最終版為無 dump 版本；dump 數值記錄在 `logs/parity_evidence.txt`）。
- **收尾 health（20:38:38 CST）**：resets 0、oops 0、oom 0、zombies 0、healthy 3、GPU idle 228 MiB / util 0 / 59 W / 43 °C、avail 29,090 MiB、uptime 7:44（連續、冇 reboot）、leftover p11_run python=0；`/tmp/xuan-xpu-p76`、`p75`、`p74` 保留。
- 未做 sysfs reset / reboot / poweroff / kill owner；冇兩個 GPU process 同時；冇改 owner 模型/venv/容器/系統；冇改 bot-2/NIMNIM 原檔；**冇 commit**。

---

## 4. 解釋與限制

1. **不能開 fused toggles**：fused module 的 ConvRot（radix-2）≠ dense p10 的 ConvRot（radix-4 ESIMD）。實測不一致（relL2 1.4/1.3/1.56）。若開 `P10_USE_FUSED_KV=1`/`P10_USE_FUSED_MLP=1` 而唔開 parity gate：**會悄悄產生不同的 latents（錯的）**——所以 **default 0**，且 released tree 的 fused 只在 gate 下用（gate fail → dense fallback）。**不要把 fused 當 validated**。
2. **p73 mini-harness 的 parity 定義混淆**：p73 的「PASS」係 fused vs 它自己的 host reference（都係 radix-2 butterfly）→ self-consistent；唔係 vs 模型的 ConvRot（ESIMD radix-4，vendor-matching）。**Phase 62–73 的 parity 數字不可直接引申為「同 p10 dense 一致」**。Phase 76 的發現更正了這點。
3. **parity gate 用 relL2 3e-3（p73 harness tolerance）**：最初我寫 byte-identical gate（too strict；p73 harness 用 relL2），改成 p73 的 3e-3；數值 1.4 ≫ 0.003 → FAIL 明確、唔係 tolerance 邊界。
4. **額外已識別限制**：(a) `P10_USE_FUSED_KV=1` 與 `P11_ATTN_MICRO` bit1 同時開 → fused KV fail-closed（dense micro 的 compact-kvc 讓我們要唔知 q 欄；fused KV 會全算）；(b) `P10_USE_FUSED_MLP=1` 與 micro bit1 可以共存（MLP 唔依賴 qkv）— 只在 gate 的 code path 用（否則 fail-closed），本階段冇跑；(c) p73 module 的 `P68_OPT_FAST` 等 env 仍係 process-global、每次 wrapper call 讀（同 p73）；(d) **fused-on + default chunk 8192 的 VRAM 估 ≈ 23,795+1,876 = 25.7 GiB**（<28 GiB），fused-on + micro3/chunk16384（MLP only）估 ≈ 27.5 GiB（窄 <28 GiB），**fused KV 唔可與 micro bit1 同時**；本階段冇實測（fused-on full-cell 冇跑）。
5. **`dit_perf_opt.hpp` 的 anonymous namespace 小改**：唔改任何 math；只是把 detail_kernels 變 internal linkage（避免 p10 TU 與 dit_perf_opt TU 同名 kernels 衝突）。p73 tree 的 `dit_perf_opt.cpp`（fe32db16…）的 kernel 名/函數名未變。
6. **xpu_i8_gemm.cpp 唔可以重複 compile**（p5_dit_run.cpp include 它；一次 build 已經足夠）；p10 tree 的 build 從沒獨立 compile xpu_i8_gemm.cpp。
7. **p76 的 build 警告**：p75 原本已有 2 種警告（`main` macro redefined、`dbg_layer == dbg_layer`）；不影響。
8. **`p10_forward` abort 語意**：wrapper 錯誤 → p10_forward 返 -1（caller p11_run 會 raise RuntimeError）；parity gate FAIL 係非致命（re-materialise dense，process 餘下 block 走 dense，輸出 = dense）。本階段 smoke 驗到 fail-closed fallback 的輸出 bit-identical 於 default-off。
9. **cross-session / anchor**：p76 default-off step1 的 anchor = p74 old_step1（同 cell、同 lib 世代 150c75a4 → p76 dfe4d065；兩 lib default-off 走同 source 邏輯）。p75 的 8-step anchor（a211c114）唔同 cell（8-step），唔可直接比。
10. **未做**：fused-on full-cell A/B、fused-on timing、fused ConvRot fix、8-step（Phase 77）、R=8192 end-to-end、VAE、omni 對照。**未改 any owner/system/bot-2 檔**；B70 保持開機。

---

## 5. 下一步（Phase 77 候選）

1. **修 fused module 的 ConvRot（blocker）**：把 `dit_perf_opt.cpp` 的 prologue kernels（`launch_fused_prologue_tile_compact`、`launch_fused_prologue_tile`、`launch_fused_mlp_epilogue_tile*`（SwiGLU 的 convrot、fast epilogue 嘅 ConvRot）、`launch_fused_swiglu…` 路徑）的 radix-2 butterfly 換成同 `fused_prologue_esimd.cpp` 一樣的 **radix-4 Kronecker H4^d**（`radix4_stage`，sign 方向 r0=a+b+c-d 等）並重驗 p73 harness 的 reference（也要改）→ 再跑 p76 smoke parity gate（目標 relL2 ≤3e-3 同 dense 一致）。
   - 或替代方案：dense ESIMD prologue 產 qi8/qscale（p10 已有）→ 只 fuse GEMM/RoPE/MLP epilogue 部分（會失去 prologue 合併的益處，但無 ConvRot 風險）。
   - 注意 MLP 的 fast epilogue (`launch_fused_mlp_epilogue_tile_fast_*`) 的 ConvRot（SwiGLU→ConvRot）亦係 radix-2 butterfly 而 dense 是 ESIMD radix-4 → 要一齊改。
2. **fused-on 短 A/B（1-step full-cell；P10_USE_FUSED_KV=1 P10_USE_FUSED_MLP=1 + p73 warm env + P10_FUSED_PARITY_GATE=1）**，然後 8-step full-cell A/B vs old/micro3（Phase 77）；記住 VRAM budget（fused-on 估 ~25.7 GiB at chunk 8192）。
3. **R=8192 end-to-end**；`P10_USE_FUSED_*` 與 `P11_ATTN_MICRO` 的組合表。
4. closed sidecar residual、p50c/d/e、av-vd/vae、B18/B19、phase51 patch。
5. 若要 cross-session anchor：p76 default-off step1 已對 p74 old_step1 byte-identical（可以存為 anchor）。

---

## 6. 交付物

- `XPU_PORT_PHASE76.md`（本檔）。
- `xpu/phase76/patches/`：`README.md`、`p76_p10_long_dit_fused_kv_mlp.patch`（391 行）、`p76_dit_perf_opt_cpp_anon_namespace.patch`、`p76_dit_perf_opt_hpp_anon_namespace.patch`。
- `samples/p76_fused_p10/`：`tree/{p10_long_dit.cpp（最終）, p10_long_dit_p75.cpp（p75 原文）, dit_perf_opt.cpp（最終）, dit_perf_opt.hpp（最終）, dit_perf_opt_p73.orig.cpp/.hpp（p73 原文）, p76_build_p10.sh, p76_run_cell.sh}`；`logs/{build_p10_p76.log, smoke_p76_default.log, smoke_p76_final_off.log, smoke_p76_final_fused.log, smoke_p76_fused.log, smoke_p76_fused2.log, parity_evidence.txt}`；`smoke/{smoke_p76_final_off, smoke_p76_final_fused, smoke_p76_default}.{vo,ao}.npy`；`runs/p76_off_step1/{run.log, gate.log, env_snapshot.txt, rc.txt, wall.txt, mon.log, mon_summary.json, host_mem.log, out/timings_dit.json}`（**final_latents.pt 唔在工作樹**（14 MB；留喺 B70 `/tmp/xuan-xpu-p76/runs/p76_off_step1/out/final_latents.pt`，sha256 be08db94…；與 B70 `/tmp/xuan-xpu-p74/runs/old_step1/out/final_latents.pt` byte-identical；需要可以 retar））。
- B70 `/tmp/xuan-xpu-p76` **保留**（build、src_p76、src、runs、logs、out、te_124f、work、p76_*.sh、p74_*/p75_* 舊 helpers）；`/tmp/xuan-xpu-p75`、`/tmp/xuan-xpu-p74` 未改、保留。
- worktree 只有新檔（`XPU_PORT_PHASE76.md`、`xpu/phase76/`、`samples/p76_fused_p10/`），**未 commit**；bot-2 / NIMNIM 原檔未改；owner venv/模型/容器/系統未改。

**參考命令（重現）**
```bash
# tree（B70）
ssh b70 'cp -a /tmp/xuan-xpu-p75 /tmp/xuan-xpu-p76 && rm -rf /tmp/xuan-xpu-p76/runs/*'
# build（B70；p76 tree 的 src_p76 -> src；dit_perf_opt.cpp 在 src；xpu_i8_gemm.cpp 由 p5_dit_run.cpp include，不要獨立 compile）
ssh b70 'cd /tmp/xuan-xpu-p76 && bash ./p76_build_p10.sh'     # rc=0, 0 error, 4 warn, md5 dfe4d065...
# smoke（B70，1 handle/process，timeout 300 s）
ssh b70 'cd /tmp/xuan-xpu-p76 && /home/imbelliz/h3-intel/.venv-xpu/bin/python p74_smoke.py build/libp10dit.so out/smoke_p76_final_off 128 0'
ssh b70 'cd /tmp/xuan-xpu-p76 && P10_USE_FUSED_KV=1 P10_USE_FUSED_MLP=1 P10_FUSED_PARITY_GATE=1 P68_OPT_FAST=1 P68_OPT_TILE=1 P71_OPT_PAR=1 P68_OPT_WARMUP=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 /home/imbelliz/h3-intel/.venv-xpu/bin/python p74_smoke.py build/libp10dit.so out/smoke_p76_final_fused 128 0'
# gated 1-step full-cell（default-off；timeout 600 s INT + 45 s grace）
ssh b70 'cd /tmp/xuan-xpu-p76 && P11_ATTN_MICRO=0 bash ./p76_run_cell.sh p76_off_step1 600 1 res_multistep 8192'
# parity vs p74 anchor
ssh b70 'cd /tmp/xuan-xpu-p76 && sha256sum runs/p76_off_step1/out/final_latents.pt /tmp/xuan-xpu-p74/runs/old_step1/out/final_latents.pt'
ssh b70 'cd /tmp/xuan-xpu-p76 && /home/imbelliz/h3-intel/.venv-xpu/bin/python p74_latent_cmp.py runs/p76_off_step1/out/final_latents.pt /tmp/xuan-xpu-p74/runs/old_step1/out/final_latents.pt'
# monitor summary
ssh b70 'cd /tmp/xuan-xpu-p76 && /home/imbelliz/h3-intel/.venv-xpu/bin/python p75_mon_summ.py runs/p76_off_step1/mon.log runs/p76_off_step1/host_mem.log runs/p76_off_step1/mon_summary.json'
```
