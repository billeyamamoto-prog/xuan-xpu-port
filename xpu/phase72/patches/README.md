# Phase 72 patches — warm vs cold separation（P71 lane0/warm-up）；單次 gated R=64 run（GATE PASS；warm KV 7.23 ms／MLP 1.98 ms，cold 開銷 = 97.5%／99.3%）

Phase 72 = p71 tree（src `dit_perf_opt.cpp` fe32db16… **未改**、hpp 3677dad6… 未改、`xpu_i8_gemm.cpp` 6bbea47f… 未改）**只加最少量 harness 改動**：`--repeat <n>`（default 0 = p71 行為逐 bit 不變）→ 同一個 process／同一個 queue，第一次 call（cold）之後，同一 device buffers 再 call `n` 次（warm），逐次印 `[P68REP]` 的 wall + wrapper stage breakdown；**唔改 kernel**。→ 單次 gated native R=64 run（新 tag `minharness_mlp_R64_p72_warmcold`，env 同 p71，`--repeat 2`）**rc=0、wall 1.2505 s、GATE PASS、gate failures=0、parity 逐位同 p67–p71**；**warm：fused_kv 7.23 ms（cold 289.92；40× 快）、fused_mlp 1.98 ms（cold 302.78；153× 快）**；**Phase 71「mixed timing」證實係 first-launch cold cost 污染**（KV prologue 111.35→6.72、RoPE 154.69→0.037、MLP epilogue 252.85→0.581；cold 開銷佔 97.5%／99.3%）。
`/tmp/xuan-xpu-p72` = `cp -a /tmp/xuan-xpu-p71`（p71/p70/p69/p68c/p68b/p68/p67 tree 未改；bot-2/NIMNIM 原檔未改）；詳細數據/分析：`XPU_PORT_PHASE72.md`。samples：`samples/p72_minharness/{tree,scripts,logs,runs}`。

## (A) 改動（vs p71 tree；`patch -p1`，已在 B70 dry-run PASS 並套用後 md5 = p72）

| patch | 內容 |
|---|---|
| `p72_harness_warmcold_repeat.patch` | `src/xpu_p57_fused_small_test.cpp`（ee648d32… → **3a9c688eb0bc7312e72926c0bcaa9085**）：(1) `CaseCfg` 加 `int32_t repeat = 0;`；(2) argv 加 `--repeat <n>`；(3) 第一個 KV call（cold）之後、D2H 之前：對同一 `d_x`／`d_q/d_k/d_v`（同一 `d_dlw`）做 `repeat` 次 `launch_fused_kv_projection`，每次印 `fused_kv[warm call k] ok=… err='' launches=… wall_ms=…` 及 `[P68REP] kind=kv call=warm<k> wall_ms=… stages_ms=… prologue=… gemm=… rope=…`；(4) 第一個 MLP call（cold）之後、`--mlp-blocks` 之前：同一 buffers `d_delta` 再 call `repeat` 次 `launch_fused_mlp_swiglu`，印 `fused_mlp[warm call k] …` 及 `[P68REP] kind=mlp call=warm<k> wall_ms=… stages_ms=… prologue=… gemm=… epilogue=…`；(5) `[harness] asan_build=… R=%d repeat=%d` 加印 repeat。**冇改** kernel 算術、wrapper（`dit_perf_opt.cpp` fe32db16…、hpp 3677dad6…、`xpu_i8_gemm.cpp` 6bbea47f… 不變）、`--mlp-blocks` 語意、gate/ref、tile plan、`P66_PROFILE*`、`P71_OPT_PAR`/`P68_OPT_WARMUP` env 語意。**註**：warm loop 在 D2H 之前 → gate/parity 由最後（warm）call 的輸出計；kernel 決定性，數值同 cold／p71 逐位相同（KV q/k/v 2.908220e-03 / 2.862497e-03 / 1.724066e-03、MLP delta 1.149935e-04）。 |
| `p72_build_minharness_script.patch` | p71 build → p72：目錄 `/tmp/xuan-xpu-p72`、binary `xpu_p72_minharness_{native,preflight}`；flags 不變（icpx 2026.2.1 + dnnl 2026.1.1）。 |
| `p72_preflight_script.patch` | p71 preflight → p72：目錄/binary 改 p72。 |
| `p72_run_minharness_script.patch` | p71 run → p72：目錄/binary/tag 預設 `minharness_mlp_R64_p72_warmcold`；**加第 8 個 positional `REPEAT`（default 0）→ argv 傳 `--repeat ${REPEAT}`**；argv/env_snapshot 加 `--repeat` 欄、`ph72:` 行；`leftover p72 procs`。timeout/monitor/gate 不變。 |

- **為何唔用 `--mlp-blocks 1`**：p64 harness 的 `--mlp-blocks` 只係 **MLP wrapper** 的第一個 MLP call 後再做 N 次 MLP timing block，**唔包 KV、唔印 stage breakdown**（只印 `fused_mlp[timing blk k] … wall_ms`），唔可以同時做 KV＋MLP 的 cold/warm 對照；`--mlp-blocks` 保留原狀（default 0）。
- **來源**：p71 tree（src fe32db16… = p70 b1e3ed94… + lane0 WG-parallel + warm-up；hpp 3677dad6…；harness ee648d32…；`xpu_i8_gemm.cpp` 6bbea47f…）。**p72 冇改任何 kernel／wrapper 檔**（md5 同上）。

## (B) 驗證（唔上 GPU，除咗那一次）

- build（`p72_build_minharness.sh`）：preflight rc=0、native rc=0、**0 err / 0 warn**；native **96a88349ddb3b64b93bf6c9b72e78df7**、preflight **a044c3f6c37ff84d59e9d577f375cbc3**；src fe32db16…（未改）、hpp 3677dad6…（未改）、harness **3a9c688e…**、xpu_i8_gemm 6bbea47f…（未改）；native `__asan`=0、DeviceSanitizer=0；preflight `__asan`=688；`T xpu_i8_gemm_bf16`／`T xpu_i8_gemm_f32` 有；`ldd` dnnl=1。
- ASan `--no-gpu`：default R=1 → rc=0（`15b75073…`）；p71 env R=1 → rc=0（`d4c07ebb…`）；`--no-gpu --mlp --R 1 --S 128 --Sp 128 --repeat 1` → rc=0（`bad879c7…`；repeat=1 有印）；rehearse R=64 → rc=0（`11757504…`；kv tile=5 / mlp tile=1，bounds ok=1）；reject `--no-gpu --reject-test --R 1 --S 8` → **7/7 PASS**（`20ca3f07…`）。
- WI/SLM（`P68_OPT_FAST=1 P71_OPT_PAR=1 P68_OPT_WARMUP=1`，R=64）：KV prologue 32×256=8,192 WI / 65,536 B；KV RoPE **57,344 WI = 256 B/WG**；MLP prologue 64×256=16,384 WI / 131,072 B（cap 剛好）；MLP fast epilogue 16,384 WI / 65,536 B；warm-up dummy VRAM ~117 MB / 154+77 MB → 實測 VRAM peak 1,136 MiB。warm call 同一 tile plan（plan 行在 warm call 都印）。全部 ≤ 98,304 WI、≤ 131,072 B。

## (C) 唯一一次 GPU run（`minharness_mlp_R64_p72_warmcold`，10:16:56Z–10:16:58Z）— GATE PASS

- 命令：`cd /tmp/xuan-xpu-p72 && bash ./p72_run_minharness.sh minharness_mlp_R64_p72_warmcold 300 64 0 128 128 0 2`（script 預設 `P68_OPT_FAST=1 P68_OPT_TILE=1 P71_OPT_PAR=1 P68_OPT_WARMUP=1 P69_KV_SLM_CAP=65536 P69_MLP_SLM_CAP=131072 P66_PROFILE=1 P66_PROFILE_VERBOSE=1 P66_PROFILE_MAIN=1`；argv 加 `--repeat 2`）。
- **rc=0、wall 1.250505116 s、GATE: PASS、gate failures=0**；parity **逐位同 p67–p71**：KV q/k/v relL2 **2.908220e-03 / 2.862497e-03 / 1.724066e-03**、MLP delta **1.149935e-04**；ALLROWS finite q=1 k=1 v=1 rows=64、delta=1 rows=64。
- **cold（第一 call）**：`fused_kv` wall_ms=**289.931**（wrapper 289.921；prologue **111.346** / gemm 0.519 / rope **154.688**；other 23.189；alloc 0.177）；`fused_mlp` wall_ms=**302.789**（wrapper 302.782；prologue 0.670 / gemm 0.584 / epilogue **252.854**；other 48.052；alloc 0.621）。
- **warm（`--repeat 2`；warm0／warm1）**：**KV** `[P68REP] kind=kv call=warm0 wall_ms=7.235 prologue=6.722 gemm=0.465 rope=0.037`、warm1 `wall_ms=7.228 prologue=6.725 gemm=0.460 rope=0.037`；**MLP** `[P68REP] kind=mlp call=warm0 wall_ms=1.982 prologue=0.847 gemm=0.530 epilogue=0.581`、warm1 `wall_ms=1.945 prologue=0.838 gemm=0.515 epilogue=0.579`。**cold→warm：KV 40.1× 快（−282.69 ms）、MLP 153× 快（−300.80 ms）；cold 開銷佔 97.5%／99.3%。**
- tile plan：KV `rt=32 tiles=2 prologue_slm=2048 prologue_wi=8192 rope_wi=57344 slm_cap_used=65536 slm_total=65536 opt_par=1 warmup=1`；MLP `rt=64 tiles=1 prologue_slm=2048 epilogue_slm=1024 fc1_f32=1 opt_tile=1 opt_fast=1 slm_cap_hw=131072 slm_cap_used=131072 slm_total=131072 opt_par=1 warmup=1`（warm call 同一內容）。
- GEMM：cold KV tile0 0.259 hit（cache_miss=1）、tile1 0.260 hit；cold MLP fc1 0.317 hit（miss=2 = warm-up）、fc2 0.267 hit；**warm 全 hit、cache_miss=0**。
- health：resets **0→0**、Oops 0→0、OOM 0→0、zombies 0→0、healthy **3→3**、VRAM peak **1,136 MiB**、host avail min **28,658 MiB**、power peak **89 W**、temp 44 °C、uptime 5:22、leftover procs=0；無 retry、無第二 run/shape；無事故。
- **結論**：**Phase 71 的「mixed timing」係 first-launch cold cost 污染**（warm steady-state：KV 7.23 ms、MLP 1.98 ms、全部 stage < 7 ms）；仍需 Phase 73：**warm 對 warm 的 parallel vs serial A/B**（p70 的 serial 數字同樣係 cold，唔可以直接比）、外鄉人修正版 RoPE/epilogue/atomic fetch-max/warm-up、fused A/B vs dense/omni、R=8192 p10、attention micro-opt、p50c/d/e、av-vd/vae、B18/B19、phase51 patch。詳見 `XPU_PORT_PHASE72.md` §5–§6。
- samples：`samples/p72_minharness/{tree,scripts,logs,runs/minharness_mlp_R64_p72_warmcold}`；B70 `/tmp/xuan-xpu-p72` 保留；**未 commit**。

## (D) 外鄉人最新更正（coordinator FYI msg_265450efe591；未 B70，待 Phase 73 驗證）

外鄉人 Phase 71/72 分析更正：Phase 70 WG-parallel ConvRot/rowmax 其實比 lane0 serial 慢（g=256 每組加 8 個 group_barrier；MLP epilogue 448 barriers/row）；Phase 71 MLP prologue 28× 係因為 R_t 2→64 少 tile launch（唔係並行化）；**最新版本已退回 lane0 serial ConvRot/rowmax、RoPE serial default（parallel opt-in）、GEMM warm-up default true + mutex warmed keys**（預期 @R64 KV ~100–130 ms、MLP ~90–130 ms，仍係 analysis、未 B70；epilogue per-row 3.4 ms/row 不變）。→ **p72 的 gated run 用 Phase 71 tree（WG-parallel default + warm-up、未換版）量度**；**呢個 serial + warm-up 最新版待 Phase 73 驗證**。本階段只證明「Phase 71 mixed timing 係 first-launch cold cost 污染」（warm KV 7.23 ms／MLP 1.98 ms），**未**證明 parallel 快過 serial（p70 serial 數字同樣係 cold，要 Phase 73 warm 對 warm A/B）。
