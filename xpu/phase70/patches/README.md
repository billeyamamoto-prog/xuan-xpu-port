# Phase 70 patches — p68c fast-epilogue 合併到 p69 tree + 單次 gated R=64 run（GATE PASS）

Phase 70 = p69 tree（含 runtime SLM cap 查詢 + `P69_*_SLM_CAP` 預算）**最小併入** p68c fast epilogue（bot-2 設計：SwiGLU → `sw_temp[R,ffn]` f32 global USM、ConvRot 只用 `groupbuf[g]` 1,024 B/WG SLM）→ 一次 gated native R=64 run（新 tag `minharness_mlp_R64_p70_fast`）**GATE PASS**。
`/tmp/xuan-xpu-p70` = `cp -a /tmp/xuan-xpu-p69`（p69/p68c/p68b/p68/p67 tree 未改）；詳細數據/分析：`XPU_PORT_PHASE70.md`。samples：`samples/p70_minharness/{tree,scripts,logs,runs,tests,probe}`。

## (A) 合併（vs p69 tree；`patch -p1`，已在 B70 dry-run PASS）

| patch | 內容 |
|---|---|
| `p70_dit_perf_opt_merge_fast.patch` | `src/dit_perf_opt.cpp`（8d561804… → **b1e3ed94aefb545e3f6b979f06c45e4d**）：(1) 換入 p68c（c84c73df…）fast epilogue：`p68_opt_fast()`（`P68_OPT_FAST=1`，default OFF）、`opt_tile = p68_opt_tile() \|\| opt_fast`、`slm_epilogue_per_wg = opt_fast ? g*4 : …`、`d_sw_temp = malloc_device<float>(R*ffn)`（3.67 MB at R=64；所有 error path + exit free）、epilogue 呼叫走 `launch_fused_mlp_epilogue_tile_fast_{f32in,bf16in}`、MLP plan print 加 `opt_fast=`；(2) 新 kernel `launch_fused_mlp_epilogue_tile_fast_impl<TIn>` + `_fast_f32in`/`_fast_bf16in`（SwiGLU→sw_temp global f32；ConvRot per group 用 `gbuf[g]` SLM；rowmax lane0 → `gbuf[0]`；quant 讀 swr；nearbyint clamp ±127；SLM g*4 = 1,024 B/WG）；(3) 套回 p69 cap 塊：`p69_env_slm_cap`/`p69_slm_budget`/`p69_device_slm_cap` helpers、KV/MLP wrapper `p69_hw_slm_cap`/`slm_cap_hw`/`slm_cap = p69_slm_budget(slm_cap_hw, "P69_KV_SLM_CAP"/"P69_MLP_SLM_CAP")`、tile plan print `slm_cap_hw/slm_cap_used/slm_total`。**未改** kernel 算術/gate/ref/toggles。 |
| `p70_dit_perf_opt_hpp_merge_fast.patch` | `include/xpu_dit_perf_opt/dit_perf_opt.hpp`（98eceb0e… → **3677dad657e1721e0115bb63016473aa**）：`launch_fused_mlp_epilogue_tile_fast_f32in` / `_fast_bf16in` 宣告。 |
| `p70_build_minharness_script.patch` | p69→p70 build script：目錄/binary `xpu_p70_minharness_{native,preflight}`；flags 不變（icpx 2026.2.1 + dnnl 2026.1.1）。 |
| `p70_preflight_script.patch` | p69→p70 preflight script：目錄/binary 改 p70。 |
| `p70_run_minharness_script.patch` | p69→p70 run script：目錄/binary/tag 預設 `minharness_mlp_R64_p70_fast`；**加 `P68_OPT_FAST=${P68_OPT_FAST:-1}`**（本階段 fast epilogue 預設開；`P68_OPT_FAST=0` 可回 p69 compact 路徑）；env_snapshot 加 `P68_OPT_FAST` 欄；`ph70:` 行。timeout/monitor/gate 不變。 |

- **來源**：p69 tree（8d561804… = p68b 0de87048… + p69 cap 塊；hpp 98eceb0e…）；p68c tree（c84c73df… = p68b + fast epilogue；hpp 3677dad6…）；harness ee648d32…、`xpu_i8_gemm.cpp` 6bbea47f… 未改。p68c 係 **基於 p68b compact**（`P68_OPT_TILE`）之上：fast 隱含 compact prologue（`opt_tile = p68_opt_tile() || opt_fast`）；本階段開 `P68_OPT_FAST=1 P68_OPT_TILE=1`，KV 走 compact prologue（rt=32、`P69_KV_SLM_CAP=65536`），MLP rt=64（1 tile、SLM prologue 131,072 = cap 剛好、epilogue 65,536 B）。

## (B) 驗證（唔上 GPU）

- build（`p70_build_minharness.sh`）：preflight rc=0、native rc=0、**0 err / 0 warn**；native **8d629b1d613c2f0690b0e8b4003d8708**、preflight **5da5f033f726ad4a5452d906b9f35368**；native `__asan`=0、DeviceSanitizer=0；preflight `__asan`=688；`T xpu_i8_gemm_bf16`/`T xpu_i8_gemm_f32` 有；`ldd` dnnl=1。
- ASan `--no-gpu`：R=1 default → rc=0（104fbd40…）；fast env R=1 → rc=0（859def7d…）；rehearse R=64 → rc=0（7e21f607…；p64 靜態 plan kv tile=5 / mlp tile=1，bounds ok=1）；reject `--no-gpu --reject-test --R 1 --S 8` → **7/7 PASS**（1a1a2939…）。
- CPU host-device parity（`tests/test_fast_epi.cpp`，i5-13600K，無 XPU）：fast epilogue vs p67 epilogue → **R=1 0 / 14,336 int8 mismatch；R=2 0 / 28,672**（scale 0.14122014 相同）→ exact。
- WI/SLM（`P68_OPT_FAST=1`，R=64）：KV prologue 32×256=8,192 WI / 65,536 B；RoPE 32×56=1,792 WI；MLP prologue 64×256=16,384 WI / 131,072 B（cap 剛好）；MLP fast epilogue 64×256=16,384 WI / 65,536 B（+ sw_temp global 3.67 MB）。全部 ≤ 98,304 WI、≤ 131,072 B。

## (C) 唯一一次 GPU run（`minharness_mlp_R64_p70_fast`，08:57:23Z–08:57:25Z）— GATE PASS

- 命令：`cd /tmp/xuan-xpu-p70 && bash ./p70_run_minharness.sh minharness_mlp_R64_p70_fast 300 64 0 128 128 0`（script 預設 `P68_OPT_FAST=1 P68_OPT_TILE=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`）。
- **rc=0、wall 1.133234695 s、GATE: PASS、gate failures=0**；parity **逐位同 p67/p68/p69**：KV q/k/v relL2 **2.908220e-03 / 2.862497e-03 / 1.724066e-03**、MLP delta **1.149935e-04**；ALLROWS finite q=1 k=1 v=1 rows=64、delta=1 rows=64。
- **timing**：`fused_kv` launches=**6** wall_ms=**237.791**（xmx_calls=2、rope=2；prologue=102.356 gemm=20.186 rope=115.037）— 同 p69 237.973（−0.08%，KV 不變）；`fused_mlp` launches=**4** wall_ms=**281.972**（xmx_calls=2、epilogue=1；prologue=18.985 gemm=44.538 epilogue=217.537）— p69 386.637 → **−27.1%（−104.7 ms）**。
- tile plan：KV `rt=32 tiles=2 prologue_slm=2048 prologue_wi=8192 rope_wi=1792 opt_tile=1 slm_cap_hw=131072 slm_cap_used=65536 slm_total=65536`；MLP `rt=64 tiles=1 prologue_slm=2048 epilogue_slm=1024 fc1_f32=1 opt_tile=1 opt_fast=1 slm_cap_hw=131072 slm_cap_used=131072 slm_total=131072`。
- GEMM：KV tile0 M=32 19.926 ms miss + tile1 hit 0.261 ms；MLP fc1 M=64 16.161 ms miss、fc2 M=64 28.377 ms miss（2 misses、0 hits）。
- health：resets **0→0**、Oops 0→0、OOM 0→0、zombies 0→0、healthy **3→3**、VRAM peak **855 MiB**、host avail min **28,691 MiB**、power peak **89 W**、temp 44 °C、uptime 4:03（無 reboot/poweroff）、leftover procs=0；no retry、no second run/shape；無事故。
- **結論**：fast epilogue 數值正確（GPU 首次）且 MLP −27.1%；但仍 ~282 ms（epilogue 217.5 = 77% wall，lane0 串行 ConvRot/rowmax 未改；prologue SLM 頂 cap 只 1 tile；GEMM 冷啟 44.5 ms）→ Phase 71 做 kernel 內 WG 並行化 + warm-up/M key + compact/fast 合併比較。
- samples：`samples/p70_minharness/{tree,scripts,logs,runs/minharness_mlp_R64_p70_fast,tests,probe}`；B70 `/tmp/xuan-xpu-p70` 保留；**未 commit**。
