# Phase 73 patches — warm 對 warm A/B（serial lane0 vs p71 WG-parallel）；兩個 gated `--repeat 2` run（都 GATE PASS；warm steady-state WG-parallel 快 serial 4.56×）

Phase 73 = **p72 tree 原封不動**（src `dit_perf_opt.cpp` fe32db16… **未改**、hpp 3677dad6… 未改、`xpu_p57_fused_small_test.cpp` 3a9c688e… 未改、`xpu_i8_gemm.cpp` 6bbea47f… 未改）＋ 只改 scripts（目錄/binary 改 p73；`P71_OPT_PAR` 預設 0 = serial 變體；`ph73:` 行）。**Reconcile 判定**：p72 tree 的 `P71_OPT_PAR=0`（else-branch）**等價**外鄉人（bot-2）Phase 71/72 的「serial ConvRot/rowmax（lane0）＋ RoPE serial default ＋ warm-up」——逐段比對 bot-2 tarball（src `dab1d595…`、hpp `7cf6d545…`；p70-lineage：缺 `q_out`／`xpu_i8_gemm_f32` fc1 f32／p68c fast epilogue／P69 SLM cap／`--repeat` harness）同 p72 tree 的 serial branch：同 loop 次序、同 barrier 次序、同 `inv_sqrt_g`、同 `nearbyint`、同 double qsq/ksq → double sqrt、同 `ensure_gemm_warmed`；**唯一 bot-2 差異係 `std::mutex g_warmed_gemm_mutex`，未帶入**（單 process/queue/handle 無影響；記 Phase 74）。
→ **同一 tree 兩個 env 各一次 `--repeat 2` gated native R=64 run**：`minharness_mlp_R64_p73_serial`（`P71_OPT_PAR=0`）與 `minharness_mlp_R64_p73_parallel`（`P71_OPT_PAR=1`）：**兩次都 rc=0、GATE PASS、gate failures=0、parity 逐位同 p67–p72**；**warm steady-state：KV 6.72 vs 11.61 ms（1.73×）、MLP 2.49 vs 30.37 ms（12.2×）、合計 9.21 vs 41.98 ms（4.56× 快）**；serial 的 KV prologue 10.96／RoPE 0.175／MLP prologue 17.18／MLP epilogue 12.68 ms 都係 warm 慢者。
`/tmp/xuan-xpu-p73` = `cp -a /tmp/xuan-xpu-p72`（p72/p71/p70/p69/p68c/p68b/p68/p67 tree 未改；bot-2/NIMNIM 原檔未改）；詳細數據/分析：`XPU_PORT_PHASE73.md`。samples：`samples/p73_minharness/{tree,scripts,logs,runs,tests}`。

## (A) 改動（vs p72 scripts；`patch -p1`，已在 B70 dry-run PASS 並套用後 md5 = p73）

| patch | 內容 |
|---|---|
| `p73_build_minharness_script.patch` | `p72_build_minharness.sh` → `p73_build_minharness.sh`：目錄 `/tmp/xuan-xpu-p73`、binary `xpu_p73_minharness_{native,preflight}`；flags 不變（icpx 2026.2.1 + dnnl 2026.1.1）。 |
| `p73_preflight_script.patch` | p72 preflight → p73：目錄/binary 改 p73。 |
| `p73_run_minharness_script.patch` | p72 run → p73：目錄/binary/tag 預設 `minharness_mlp_R64_p73_serial`；**`P71_OPT_PAR` 預設改 0**（serial 變體；`P71_OPT_PAR=1` 跑 parallel）；`ph73:` 行；**第 8 個 positional `REPEAT` → `--repeat` 不變**（p72 已有）；timeout/monitor/gate 不變；`leftover p73 procs`。 |

- **無 kernel/wrapper patch**：`dit_perf_opt.cpp`（fe32db16…）、`dit_perf_opt.hpp`（3677dad6…）、`xpu_p57_fused_small_test.cpp`（3a9c688e…）、`xpu_i8_gemm.cpp`（6bbea47f…）**同 p72 逐一 md5 相同**。p73 tree = p72 tree 原封不動 → toggles default（unset/0）仍係 p67/p70 validated path bit-identical；parity/rounding、device pointer/event chain/≤98,304 WI/SLM cap/workspace/fail-closed 全部沿用 p72 tree。
- **為何唔直接覆蓋 bot-2 tarball**：bot-2 src 係 p70-lineage（`launch_qk_rmsnorm_rope_gather_tile` 缺 `q_out`、無 `xpu_i8_gemm_f32` fc1 f32、無 p68c fast epilogue（`sw_temp` global）、無 P69 SLM cap、無 `--repeat` harness、`use_gemm_warmup`/`use_rope_parallel` 係 struct field 唔係 env）→ 覆蓋會丟失 p67/p68c/p69/p72 的 validated 改動；serial 行為已由 `P71_OPT_PAR=0` 等價提供。
- **expr 對照（bot-2 serial 預設 vs p72 `P71_OPT_PAR=0`）**：ConvRot butterfly `if (lid==0) for len… a±b`（同）、rowmax `if (lid==0) mmax scan`（同）、RoPE serial `range<1>(total)` 1 WI/(row,head) + double qsq/ksq + double sqrt（同）、warm-up `ensure_gemm_warmed` dummy zero buffers + `xpu_i8_gemm_f32`(dst_dt=0)/`xpu_i8_gemm_bf16`(dst_dt=2) + `g_warmed_gemm_keys`（同；只差 mutex）。

## (B) 驗證（唔上 GPU，除咗那兩次）

- build（`p73_build_minharness.sh`）：preflight rc=0、native rc=0、**0 err / 0 warn**（兩個 build log 0 行）；native **88e8d1e5276636f237a932e79fe38ad9**、preflight **7457de19cb4ece03433d5a06ffb8e2c8**；src fe32db16…（未改）、hpp 3677dad6…（未改）、harness 3a9c688e…（未改）、xpu_i8_gemm 6bbea47f…（未改）；native `__asan`=0、DeviceSanitizer strings=0；preflight `__asan`=688；`T xpu_i8_gemm_bf16`／`T xpu_i8_gemm_f32` 有；`ldd` dnnl=1。
- ASan `--no-gpu`：serial default R=1 → rc=0（log `1c681bc3…`）；`P71_OPT_PAR=1 P68_OPT_WARMUP=1` R=1 → rc=0（`fb3df71d…`）；`--no-gpu --repeat 1` R=1 → rc=0（`repeat=1` 有印）；rehearse R=64 → rc=0（`d8ba9250…`；kv tile=5 / mlp tile=1，bounds ok=1）；reject `--no-gpu --reject-test --R 1 --S 8` → **7/7 PASS**（`fdf597c0…`）。
- CPU parity（`tests/test_p73_par` = p71 的 par 測試對 p73 tree；i5-13600K `aspect::cpu`，無 XPU）：**PROLOGUE-COMPACT R=2/4/8：0/10,752、0/21,504、0/43,008 int8 mismatch（exact）**；**EPILOGUE-FAST-f32in R=2/4/8：0/28,672、0/57,344、0/114,688（exact）**；**ROPE R=2：q 0／k 2 個（maxdiff 1.59e-3）／v 0；R=4：全 0；R=8：q 1 個（3.91e-3）／k,v 0**（float tree-sum last-bit，同 p71）。`tests/test_p73_par2`：EPILOGUE-COMPACT-bf16in R=2 0/28,672；PROLOGUE-P67 R=2 0/10,752。log `p73_cpu_parity.log`（03861018…）。
- WI/SLM（兩變體同一 tile plan；R=64）：KV `rt=32 tiles=2 prologue_slm=2048 prologue_wi=8192`；RoPE `rope_wi=1792 opt_par=0`（serial）／`rope_wi=57344 opt_par=1`（parallel，32 rows×56 heads×32 WG，256 B/WG）；MLP `rt=64 tiles=1 prologue_slm=2048 epilogue_slm=1024 fc1_f32=1 opt_tile=1 opt_fast=1 slm_cap_used=131072 slm_total=131072`；全部 ≤ 98,304 WI、≤ 131,072 B。

## (C) 兩個 GPU run（A serial → B parallel；第一次 PASS 才做第二次）— 兩次都 GATE PASS

- **A（serial，`P71_OPT_PAR=0`）**：`cd /tmp/xuan-xpu-p73 && P71_OPT_PAR=0 bash ./p73_run_minharness.sh minharness_mlp_R64_p73_serial 300 64 0 128 128 0 2`（18:39:55 CEST 起）。**rc=0、wall 1.401700644 s、GATE: PASS、gate failures=0**；resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3；VRAM peak **1,136 MiB**、host avail min **28,668 MiB**、power peak **92 W**、temp **44 °C**、leftover 0。
  - cold kV：`fused_kv wall_ms=351.675` wrapper 351.664（prologue 116.200 / gemm 0.523 / rope 211.601 / other 23.162 / alloc 0.175）；cold MLP：`fused_mlp wall_ms=335.153` wrapper 335.146（prologue 17.176 / gemm 0.565 / epilogue 271.606 / other 45.174 / alloc 0.624）。
  - warm KV：warm0 `[P68REP] kind=kv call=warm0 wall_ms=11.747 prologue=11.078 gemm=0.467 rope=0.191`；warm1 `wall_ms=11.614 prologue=10.962 gemm=0.465 rope=0.175`。
  - warm MLP：warm0 `[P68REP] kind=mlp call=warm0 wall_ms=34.886 prologue=21.566 gemm=0.523 epilogue=12.774`；warm1 `wall_ms=30.367 prologue=17.175 gemm=0.506 epilogue=12.675`。
  - parity：KV q/k/v **2.908220e-03 / 2.862497e-03 / 1.724066e-03**、MLP delta **1.149935e-04**；ALLROWS finite q=1 k=1 v=1 rows=64、delta=1 rows=64。
- **B（parallel，`P71_OPT_PAR=1`）**：`cd /tmp/xuan-xpu-p73 && P71_OPT_PAR=1 bash ./p73_run_minharness.sh minharness_mlp_R64_p73_parallel 300 64 0 128 128 0 2`（18:40:14 CEST 起）。**rc=0、wall 1.251817623 s、GATE: PASS、gate failures=0**；resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3；VRAM peak **1,136 MiB**、host avail min **28,643 MiB**、power peak **90 W**、temp **44 °C**、leftover 0。
  - cold KV：`fused_kv wall_ms=290.474` wrapper 290.463（prologue 110.797 / gemm 0.524 / rope 155.833 / other 23.131 / alloc 0.175）；cold MLP：`fused_mlp wall_ms=299.947` wrapper 299.940（prologue 0.656 / gemm 0.574 / epilogue 253.879 / other 44.200 / alloc 0.631）。
  - warm KV：warm0 `[P68REP] kind=kv call=warm0 wall_ms=6.742 prologue=6.233 gemm=0.462 rope=0.038`；warm1 `wall_ms=6.720 prologue=6.211 gemm=0.465 rope=0.038`。
  - warm MLP：warm0 `[P68REP] kind=mlp call=warm0 wall_ms=2.543 prologue=1.169 gemm=0.545 epilogue=0.803`；warm1 `wall_ms=2.486 prologue=1.142 gemm=0.529 epilogue=0.800`。
  - parity：同 A（逐位同 p67–p72）。
- **warm 對 warm（warm1；ms）**：KV total **6.720 vs 11.614**（parallel 1.73× 快）；KV prologue 6.211 vs 10.962（1.76×）；KV rope 0.038 vs 0.175（4.6×）；KV gemm 0.465 vs 0.465（同）；MLP total **2.486 vs 30.367**（12.2× 快）；MLP prologue 1.142 vs 17.175（15.0×）；MLP epilogue 0.800 vs 12.675（15.8×）；MLP gemm 0.529 vs 0.506；**KV+MLP total 9.206 vs 41.981（4.56× 快）**。
- **結論**：**warm steady-state 下 p71 WG-parallel 全面快過 serial lane0**；外鄉人「serial 較快」的分析未獲 B70 warm 數據支持 → **唔好 revert；Phase 74 保留 `P71_OPT_PAR=1` 為 default（可反轉 default）**。**warm 已係 ms 級**（KV 6.7 / MLP 2.5 ms）→ 下一步係 p10 pipeline/fused A/B vs dense/omni、R=8192 end-to-end、attention micro-opt、p50c/d/e、av-vd/vae、B18/B19、phase51 patch。詳見 `XPU_PORT_PHASE73.md` §5–§6。
- samples：`samples/p73_minharness/{tree,scripts,logs,runs/minharness_mlp_R64_p73_{serial,parallel},tests}`；B70 `/tmp/xuan-xpu-p73` 保留；**未 commit**。
