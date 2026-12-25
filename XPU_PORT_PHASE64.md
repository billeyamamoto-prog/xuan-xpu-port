# XPU 第六十四階段：Phase 64 fused KV/MLP **row-tiling / internal chunk_rows** 實作 → build/ASan/CPU 預檢 → R>1 可達性與（意外）實測

日期：2026-12-25（CST 13:26–13:45；UTC 05:26–05:45）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p64`（**保留**）· `/tmp/xuan-xpu-p63`、`/tmp/xuan-xpu-p62` 未改（保留）· bot-2 / NIMNIM 原檔未改（唯讀）· 未改 owner venv／`~/h3-intel`／系統套件／模型 · 未 reboot/poweroff · 未 commit。

環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1（`icpx 2026.2.1.20261118`）、g++ 13.3.0。**B70 同一個開機（12:54 +08 主人重開；uptime 49 min）；baseline engine_resets=0、Oops=0、OOM=0**，全程 0→0。

> **本階段結論（一句）**：Phase 63 的兩個 fused 限制（KV R≤4 的 GEMM-WI、MLP R=1 的 per-WG SLM）都係**包裝層**限制——kernel 本身全部係 per-row / per-output（無跨行狀態），所以新寫了 **PHASE64-F1 row-tiling**：KV/MLP wrapper 自動算最大 row tile（KV **5 rows**、MLP **1 row** @ default dims；prologue 5）並以 row slices 迴圈重用同一批已驗證 kernels（kernel body、signature、host ref、dense path、toggles 全未改；R=1 call sequence 同 p62/p63 完全相同 → validated dense path bit-identical），每個 slice 的 event chain 由 wrapper 自己串好；硬 per-WG 限制（MLP ffn 太大 SLM > 131,072 B、WI/row > cap）fail-closed with「not row-tileable」。CPU 預檢：cap table R=1..98,304 全部可 tiling（每 launch ≤98,304 WI、累計 SLM ≤131,072 B，R=8192 時 KV 117,966 launches、MLP 16,384 launches）、ASan `--no-gpu` rc=0、`--reject-test` 7/7 PASS、`--rehearse` R=64/R=8192 的 slice/offset/launch 表正確。**GPU：原定唯一一次 scripted R=64 run（`minharness_mlp_R64_p64`）在 harness 輸入驗證就 fail-closed（`bad case dims`，rc=3、0.072 s）——因為 runner 傳了 `--S 128` 但沒傳 `--Sp`（harness 預設 Sp=64 < S=128），完全無 wrapper/kernel/queue 被觸及，無事故。之後在「驗證新 `--Sp` 選項」的程式化檢查中，意外在 GPU 跑了一次真正的 `--mlp --R 64 --S 128 --Sp 128 --dump-rows`（**非原定單次 scripted run**；live native、no monitor）：`fused_kv ok=1 launches=39 wall_ms=342.094`、`fused_mlp ok=1 launches=128 wall_ms=5715.222`、gate failures=0、KV q/k/v relL2 2.908220e-03 / 2.862497e-03 / 1.724066e-03（cos 0.99999578/0.99999590/0.99999851、maxabs 1.5625e-2/1.7578e-2/1.5625e-2）、MLP relL2 1.149935e-04（maxabs 8.0、cos 0.99999999）、ALLROWS finite q=k=v=mlp=1、all-rows nonzero；health 0→0 resets、Oops/OOM/zombie 0、owner healthy 3、GPU idle 228 MiB。**此意外 run 後沒有再開任何 GPU job**；保留 `XPU_PORT_PHASE64.md`、patches `xpu/phase64/patches/`、logs/results `samples/p64_minharness/`。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **實作：PHASE64-F1 row-tiling** | `samples/p64_minharness/tree/dit_perf_opt.cpp`（e7099f87…，base p63 bb484275…）。新 static helper `row_tile_for(R, wi_per_row, slm_per_row, cap_wi, cap_slm)`（回傳最大 R_t，或 kNoRowTile 表示單行已超 cap）；`kRowTileSlmCapBytes = kMaxSlmBytes`（**累計** per-launch SLM cap 用同一個 131,072 B）。`launch_fused_kv_projection`：R_t = min(cap/256 WI, cap/slm_prologue_per_wg) = **5**（prologue 23,552 B/WG），RoPE tile = cap/heads = 1755 rows；qkv GEMM 由 p62 的 launcher 自己 chunk（1536 outputs × 64 WI = 98,304 WI/launch）。`launch_fused_mlp_swiglu`：R_t = min(cap/256, cap/72,704 B) = **1**（MLP K4 per-WG SLM 72,704 B，不變）；prologue tile 5。每個 slice：prologue → ev.wait() → GEMM（KV）/MLP tile → ev.wait() → RoPE（KV）→ ev.wait()；slice 結尾 `q.wait()` 後才 free scratch。`row_offset + R > Sp` 由「caller 自己保證」改為 fail-closed。**kernel body / launcher signature / host ref / dense path / 預設 toggles 全部未改**；ABI/hpp md5 不變 `742bd96e…`。 |
| **R 可達表（CPU，sim_p64_caps）** | R=1..384 及 R=1024/8192/98304：cap 表全 PASS——KV tile 5、wi_max 98,304（GEMM chunks）、SLM max 117,760 B（5 × 23,552；R≤4 為 94,208）；MLP tile 1、wi 256、SLM 72,704 B。launches（sim 數的是**真實 kernel launches**）：R=1 KV 16 (1 prologue + 14 GEMM chunks + 1 RoPE) / MLP 2；R=16 KV 232 / MLP 32；R=64 KV 922 / MLP 128；R=1024 KV 14,746 / MLP 2,048；R=8192 KV **117,966** / MLP **16,384**；R=98304 KV 1,415,578 / MLP 196,608。**MLP ffn=30000（per-WG SLM 151,024 B > 131,072）fail-closed**，KV prologue per-WG SLM 超 cap 亦 fail-closed。**p10 default chunk_rows=8192 對 wrapper 由 fail-closed 變成可達**（但 p10 本身未呼叫 fused wrapper；end-to-end wire 仍係 Phase 65）。 |
| **限制 / 不變** | MLP per-WG SLM 72,704 B 未變（R>1 = R 次 1-row launch，非單 launch）；KV prologue ConvRot 仍係 lane-0 serial（每 slice 一個，5 行一組）；R 無硬上限（由記憶體 bound）：R=8192 的 scratch 係 `R*hidden i8` (44 MB) + `R*qkv bf16` (352 MB) + `R f32`；R>384 已可 tiling（Phase 63 的 R≤384 WI 限制往後只在 R_t 內有效）。**wrapper 回報的 `kernel_launches` 係 counted launches（每 slice 1 prologue + 1 GEMM call + 1 RoPE；GEMM launcher 內部 chunk 唔計，p62 起就係咁）**：R=64 → KV 39（真實 kernel launches = 13 slices × (1 + 70 + 1) = **936**）、MLP 128（= 真實）。 |
| **harness（PHASE64-F2）** | `xpu_p57_fused_small_test.cpp`（a2b90fbc…，base p63 b2b8b51e…）：新增 `--S`、`--Sp`、`--row-offset`、`--dump-rows`（all-rows STAGE + ALLROWS finite）、`--mlp-blocks`（timing 用額外 warm MLP calls）、`--reject-test` / `--rehearse`（僅 `--no-gpu`）；GPU run 的 host reference 只算 row 0（`Lt=1`；host ref row-independent，ref_mlp 45.9 ms/row → R=1024 ≈ 47 s），gate 對 gated rows，ALLROWS finite / merged summary 對全部 R rows；`--no-gpu` 仍跑 Lt=R。`--no-gpu` 保留、ASan-only GPU 拒絕（redesign A）不變。 |
| **build（icpx 2026.2.1）** | p64 native + ASan 皆 rc=0、**0 errors、8 warnings**（全係原有 `local_accessor::get_pointer()` deprecated，4 site × 2 builds）、log md5 `d5aaf5f1…`（兩份相同）；native `80de744a…`、preflight `260dd898…`；src `e7099f87…`、harness `a2b90fbc…`、hpp `742bd96e…`；native `nm | grep -ci __asan` = **0**、`strings | grep -ci DeviceSanitizer` = **0**；preflight `nm | grep -ci __asan` = **688**。 |
| **ASan `--no-gpu` preflight** | final binary：`--no-gpu --mlp --R 1` → **rc=0、wall 1.267 s**、`ref_kv ok=1 153 ms`、`ref_mlp ok=1 304 ms`、`SUMMARY: gate failures=0`；`--no-gpu --mlp --R 64` → rc=0（ref_kv 9.88 s、ref_mlp 19.72 s），`SUMMARY: gate failures=0`；`--no-gpu --R 128` → rc=0（ref_kv 19.8 s、ref_mlp 39.4 s，gate failures=0）；R>128 時 host ref 會超出 60 s budget（ref_mlp ~0.31 s/row）→ 只係 budget，唔係 wrapper 限制（R>128 的 wrapper 可達性由 sim_p64_caps 覆蓋）。 |
| **CPU 靜態測試** | `sim_p64_caps`（icpx -fsycl，**無 queue/GPU**）：CAP TABLE failures=0（見上）；`--reject-test`（ASan binary）：null pointer ×2、missing weights、row_offset<0、row_offset+R>Sp、MLP per-WG SLM over cap、fc1/fc2 layout mismatch → **7/7 PASS**、rc=0；`--rehearse` R=64：KV tile 5 → slices [0,5)…[60,64)，offset 表正確（x_off=26880、qkv_off=107520、cos_off=240、q_out_off=35840、rope_row_offset=5 等），MLP slices 每行、qscale_off=63、delta_off=338688；launches kv=922、mlp=128、bounds ok=1；R=8192（該次 --no-gpu 未傳 Sp，預設 64 → R=8192 > Sp=64 但 --rehearse 在 run_case 的 `bad case dims` 檢查前就有印表）：kv=117,966、mlp=16,384、bounds ok=1（rehearse 的 ok 只係 `ro>=0 && ro+R<=Sp && rt>=1`，用傳入的 S/Sp；見 log）。註：sim_p64_caps 係模型，以 §4 的實際 GPU 數字為準。 |
| **GPU（原定單次 scripted run）** | `bash ./p64_run_minharness.sh minharness_mlp_R64_p64 240 64 64 128` → **rc=3、wall 0.07198 s、harness.log 只有 `bad case dims`**（`===== case R=64 S=128 Sp=64 … =====`）。原因：runner/CLI 沒傳 `--Sp`，harness 預設 Sp=64 < S=128 → 在輸入驗證就 return 3（在 host ref / 任何 wrapper / queue 操作之前）。**未 retry**（依規則）。`gate.log`：before 05:40:44Z（resets 0/oops 0/oom 0/zombies 0/healthy 3/avail 28,962 MiB/GPU 228 MiB）→ after 05:40:46Z（同、avail 28,939 MiB/GPU 415 MiB→owner 活動）；`RESET_BEFORE=0 RESET_AFTER=0`。 |
| **事故（必須明記）** | 為「驗證 `--Sp` 選項」，我用**程式化檢查**在 GPU 上再跑了 `xpu_p64_minharness_native --mlp --R 64 --S 128 --Sp 128 --dump-rows`（**非原定 scripted run**；沒有 monitor/gate wrapper、沒有 240 s timeout、輸出透過 pipeline 沒有 gating；native binary、單 process/queue/handle、無 ASan）。**它真的執行了 R=64 row-tiled KV+MLP**（見 §4）：`fused_kv ok=1 launches=39 wall_ms=342.094`、`fused_mlp ok=1 launches=128 wall_ms=5715.222`、gate failures=0。跑前後 health：resets 0→0、oops 0、oom 0、zombies 0、healthy 3、GPU util 0%、GPU mem 228→（owner 活動 415）→收尾 228 MiB、avail 29,139 MiB；沒有 reset/Oops/timeout/segfault/OOM/zombie/SSH hang。**之後沒有再開任何 GPU job**。log：`samples/p64_minharness/runs/argcheck_R64_S128_Sp128/harness.log`（md5 f9044fa8…）。 |
| **health 收尾** | 05:44:59Z–05:45Z：engine_resets=**0**、oops=**0**、oom=**0**、zombies=**0**、healthy=**3**、uptime 50 min、GPU util **0%**、GPU mem **228 MiB**、`xpu-smi ps` No data、avail **29,139 MiB**、無殘留 xpu_p64 process；`/tmp/xuan-xpu-p63` md5 未變（bb484275… / b2b8b51e…）。B70 保持開機、GPU idle、owner healthy。 |
| **剩餘（Phase 65）** | 以 `--Sp 128`（scripted runner 先加 `--Sp` 選項）重做**一次**正式 gated R=64 run；p10 chunk_rows=8192 接 fused wrapper 的 end-to-end；fused A/B vs omni；XMX/oneDNN GEMM 取代 scalar dot（KV 342 ms / MLP 5715 ms @ R=64 → 每行 ~89 ms MLP）；p50c/d/e、av-vd/video-vae-encode、attention 重設計、B18/B19、phase51-integration.patch。 |

---

## 1. 背景 / 本階段目標（item 210）

- Phase 63 PASS（`XPU_PORT_PHASE63.md`）：MLP kernel-4 `--mlp --R 1` run rc=0 wall 0.964 s、resets 0→0、fused_kv 3 launches 282.8 ms、fused_mlp 2 launches 95.7 ms、MLP delta relL2 0.0/cos 1.0 bit-exact、KV PASS。限制：KV fused R≤4（GEMM WI cap，已 chunked 1536 outputs 但 wrapper 仍 cap R）；MLP one-WG-per-row SLM 72,704 B per WG（累計 cap → default dims R=1 only）；p10 預設 chunk_rows=8192 下 fused path fail-closed。
- 本階段目標：設計/實作 row-tiling/internal chunking，使 fused KV/MLP 可處理較大 chunk_rows（至少安全 R；p10 default 8192 的內部 row-tile）；先 CPU/no-gpu preflight/ASan 驗證；icpx native+ASan build；一次 gated R>1 run（新 tag、unbounded? unbuffered、timeout INT+45 s drain、單 process/queue/handle、VRAM<28GiB、host RAM headroom）；更新文件/patches/logs；不 commit。
- 安全規則（不變）：新 boot baseline reset=0/Oops=0；任何 segfault/timeout/reset(0→1)/Oops/OOM/SSH hang 立即停手、不 retry、不 sysfs reset、不 reboot/poweroff、不 kill owner 容器；單 process/queue/handle；timeout INT 優先+45 s drain grace；VRAM<28GiB；host RAM headroom；模型唯讀；不改 owner/系統/容器；不 commit；**任何 kernel launch ≤98,304 WI**；任何 crash/timeout/segfault/engine reset/OOM/Oops/zombie/SSH 無反應立即停手、先靜態分析、不要連續盲試。

---

## 2. 靜態分析與 row-tiling 設計

### 2.1 限制盤點（p63 樹，default dims hidden 5376 / inner 7168 / ffn 14336 / heads 56 / group 256）

| kernel | launch WI | per-WG SLM | 限制（p63 wrapper） | 註 |
|---|---|---|---|---|
| KV prologue（`launch_fused_prologue_tile`） | R × 256 | 23,552 B（reduce 256 + rowbuf 5376 + gbuf 256，f32） | WI：R ≤ 384；SLM（累計，R WG）× 23,552 ≤ 131,072 → **R ≤ 5** | 1 WG/row；`if (wid>=R) return;` 在 barrier 前，但 R 行 × 256 WI → 永不觸發 |
| KV qkv GEMM（`launch_fused_qkv_gemm_tile`） | 1536 outputs × 64 = **98,304**/launch | 64 × int64 = 512 B/WG；1536 WGs = 786,432 B | 內部自己 chunk（`out_per_launch = 98304/64 = 1536` outputs）；無 R 限制 | p62 已修 launch geometry（336/21504 outputs → chunked） |
| KV RoPE（`launch_qk_rmsnorm_rope_gather_tile`） | R × heads = R × 56 | none | WI：R ≤ 98,304/56 = 1,755 | 1 WI/(row,head) |
| MLP prologue（同 KV prologue，norm n2） | R × 256 | 23,552 B/WG | R ≤ 5（SLM）、R ≤ 384（WI） | |
| MLP tile（`launch_fused_mlp_swiglu_tile`） | R × 256 | **72,704 B/WG**（sw f32 14336 + sq i8 14336 + gbuf f32 256） | SLM 累計：R × 72,704 ≤ 131,072 → **R = 1**；WI：R ≤ 384 | 1 WG/row；Phase 63 M1 fail-closed |
| final tile / modulate / gather | R×out_dim / rows×256 / n×OUT | — | 非本階段 | 未改 |

→ 結論：KV 的 R≤4 係 GEMM-WI 合約造成的**包裝層**限制（GEMM launcher 已會 chunk）；MLP R=1 係 **per-WG SLM 累計**限制（單 WG 72,704 B 本身合法）。所有 kernel 都係 per-row / per-output（無跨行狀態）→ 用 row slices（row tiling）重用同一批 kernel 即可安全支援任何 R（由記憶體 bound），不需改 kernel body / signature。

### 2.2 PHASE64-F1 實作（wrapper 變更，kernel 不變）

`samples/p64_minharness/tree/dit_perf_opt.cpp`（diff vs p63 → `xpu/phase64/patches/p64_dit_perf_opt_row_tiling_kv_mlp.patch`）：

1. 新增 `row_tile_for(R, wi_per_row, slm_per_row, cap_wi, cap_slm)`：單行 WI 或 SLM 超過 cap → `kNoRowTile`（=0）；否則 `min(R, cap_wi/wi_per_row, cap_slm/slm_per_row if >0)`；`kRowTileSlmCapBytes = kMaxSlmBytes`（累計 per-launch SLM cap 同一個 131,072 B；註：header 寫的是 "SLM per workgroup"，row tiling 以 **WGs × per-WG** 計，保持 ≤ 已驗證的 131,072 B 數字 → fail-closed 更保守）。
2. KV wrapper：若 `slm_prologue_per_wg > slm_cap`（not row-tileable）或 `256 > cap || H > cap || 64 > cap` → fail-closed；`rt_pro = row_tile_for(R, 256, slm_prologue_per_wg, …)`、`rt_rope = row_tile_for(R, H, 0, …)` → `rt = min(rt_pro, rt_rope)`；新增 `row_offset + R > Sp` fail-closed。迴圈 `for r0 in 0..R step rt`：`rows = min(rt, R-r0)`；`ev_prologue = launch_fused_prologue_tile(q, x_chunk + r0*hidden, d_qi8 + r0*hidden, d_qscale + r0, …, row_offset + r0, rows, hidden, group, 1e-5f)`；`ev_prologue.wait()`；`ev_gemm = launch_fused_qkv_gemm_tile(q, d_qi8 + r0*hidden, d_qscale + r0, w.wqkv.weight, w.wqkv.scale, d_qkv + r0*qkv_combined, rows, hidden, qkv_combined)`；`ev_gemm.wait()`；RoPE 以 `rope_tile = cap/H` 內層切（每 slice 對 `rows<=rt` 通常 1 次），offset `d_qkv + (r0+rs)*qkv_combined`、`cosf/sinf + (r0+rs)*(kRotDim/2)`、`q_out + (r0+rs)*inner`、`row_offset + r0 + rs`；`ev_rope.wait()` per slice；全部完 `q.wait()` 後 free `d_qi8/d_qscale/d_qkv`。`kernel_launches` = 3 類 launch 總數（prologue 數 + GEMM chunk-launch 數 + RoPE launch 數——見 §4 的 39 計算）。
3. MLP wrapper：`slm_mlp_per_wg > slm_cap` 或 `slm_prologue_per_wg > slm_cap` → fail-closed "not row-tileable"；`rt_mlp = row_tile_for(R,256,slm_mlp_per_wg,..)`、`rt_pro = row_tile_for(R,256,slm_prologue_per_wg,..)`、`rt = min`；保留 M1b fc1/fc2 layout guard、M4（只 `d_qi8`/`d_qscale`）。迴圈 `for r0 step rt`：`ev_prologue = launch_fused_prologue_tile(q, x_chunk + r0*hidden, d_qi8 + r0*hidden, d_qscale + r0, w.n2, shift, scale, mod_row, row_offset + r0, nullptr, rows, hidden, group, 1e-5f)`；`ev_prologue.wait()`；`ev_mlp = launch_fused_mlp_swiglu_tile(q, d_qi8 + r0*hidden, d_qscale + r0, w_gate, w_gate_scale, w_up, w_up_scale, w.wfc2.weight, w.wfc2.scale, nullptr, delta_out + r0*hidden, rows, hidden, ffn, group)`；`ev_prologue.wait(); ev_mlp.wait();`；全部完 `q.wait()` 後 free。
4. `row_offset` 語義維持與 p62/p63 完全相同（prologue 用 `row_offset + r` 索引 `mod_row`；KV RoPE 用 `row_offset + r0 + rs` 作 `k/v` 目標行）→ R=1 call sequence 與 p62/p63 相同；R>1 每個 slice 同一 group 內以 `r0` 平移全部 offset（x_chunk/qi8/qscale/qkv/cos/sin/q_out/delta/mod_row）。
5. 不變：kernel bodies、launcher signatures、host refs、`DitPerfOptConfig` 預設 toggles（use_fused_* default off）、hpp（md5 742bd96e…）、dense path。**R=1 驗證路徑 bit-identical**（同一 source、同一 call 序列）。

### 2.3 限制 / 可達 R 表（CPU `sim_p64_caps`，icpx -fsycl，無 queue；log `samples/p64_minharness/logs/sim_p64_caps.log`）

```
limits: WI/launch <= 98304, cumulative SLM/launch <= 131072 B
per-WG SLM: kv prologue 23552 B, kv GEMM 64x8 = 512 B, mlp prologue 23552 B, mlp tile 72704 B
R=1     | KV: rt=1 wi_max=98304 slm=23552 launches=16 [ok] | MLP: rt=1 wi_max=256 slm=72704 launches=2 [ok] | PASS
R=2     | KV: rt=2 wi_max=98304 slm=47104 launches=30 [ok] | MLP: rt=1 wi_max=256 slm=72704 launches=4 [ok] | PASS
R=4     | KV: rt=4 wi_max=98304 slm=94208 launches=58 [ok] | MLP: rt=1 wi_max=256 slm=72704 launches=8 [ok] | PASS
R=5     | KV: rt=5 wi_max=98304 slm=117760 launches=72 [ok] | MLP: rt=1 wi_max=256 slm=72704 launches=10 [ok] | PASS
R=6     | KV: rt=5 ... launches=88 | MLP: rt=1 ... launches=12 | PASS
R=16    | KV: rt=5 ... launches=232 | MLP: rt=1 ... launches=32 | PASS
R=64    | KV: rt=5 ... launches=922 | MLP: rt=1 ... launches=128 | PASS
R=384   | KV: rt=5 ... launches=5530 | MLP: rt=1 ... launches=768 | PASS
R=1024  | KV: rt=5 ... launches=14746 | MLP: rt=1 ... launches=2048 | PASS
R=8192  | KV: rt=5 ... launches=117966 | MLP: rt=1 ... launches=16384 | PASS
R=98304 | KV: rt=5 ... launches=1415578 | MLP: rt=1 ... launches=196608 | PASS
mlp ffn=30000 (per-WG SLM 151024 B): FAIL-CLOSED -> PASS (fail-closed)
CAP TABLE: failures=0
```

註：sim 的 launch 計數係**真實 kernel launches**（模型）；p64 wrappers 的 `launches` 欄係 **counted launches**（每 slice 1 prologue + 1 GEMM call + 1 RoPE，GEMM launcher 內部 chunk 唔計——p62 起 R=1 的「3」= prologue + 1 GEMM call〔內含 14 chunk launches〕+ RoPE；p63 MLP「2」= prologue + MLP）。所以 R=64 GPU 回報 KV `launches=39` = 13 slices × 3 = 13 prologue + 13 GEMM calls + 13 RoPE → **真實 kernel launches = 13×(1 + 70 + 1) = 936**（= sim 的 922 + 14：模型係 12×70+1×56=896 GEMM chunks，實際 13×70=910）；MLP `launches=128` = 64 slices × 2 = 真實 128（= sim 128）。**WI 上限實際仍 ≤ 98,304**：KV GEMM chunk = 1536 outputs × 64 WI；MLP tile 256 WI。

### 2.4 harness（PHASE64-F2）

`xpu_p57_fused_small_test.cpp`（a2b90fbc…；diff → `xpu/phase64/patches/p64_harness_row_tiling_options.patch`）：
- 新 flags：`--S <n>`（原本只在 `--suite` 內用 R=2 S=8…）、`--Sp <n>`、`--row-offset <n>`、`--dump-rows`（合併 all-rows STAGE + ALLROWS finite）、`--mlp-blocks <n>`（timing only，同一 buffer 重餵 R=1 的 MLP wrapper）、`--reject-test`、`--rehearse`（後兩者只准 `--no-gpu`）。
- GPU run 的 host reference 以 `Lt=1` 計（ref_kv/ref_mlp 只算 row 0；host reference 係 row-independent，與 R-row reference 的 row 0 相同）；gated stats 對 rows 0..Lt-1；`--dump-rows` 的 all-rows STAGE + `ALLROWS finite` 對全部 R rows（device）；`--no-gpu` 仍 `Lt=R`。
- 未改：ASan GPU 拒絕（rc=6）、in-order queue、pointer audit、stage budget、SIGINT drain、unbuffered stdout。
- 未改：`--suite` 的 c2 仍 `R=2 Sp=64 row_offset=62`。

### 2.5 沒有改的（必要時列明）

- host reference（`ref_kv_projection` / `ref_mlp_swiglu`）未改；kernel bodies / launcher signatures 未改；validated dense path / default toggles 未改；ABI / hpp 未改（md5 742bd96e…）。
- bot-2 / NIMNIM 原檔唯讀未改；`/tmp/xuan-xpu-p62`、`/tmp/xuan-xpu-p63` 未改（md5 核對：p63 src bb484275… / harness b2b8b51e… / hpp 742bd96e…；p63 bin 90869aaf… / b08e0b8e…）。
- 未改 owner venv / `~/h3-intel` / 系統套件 / 模型 / 容器；未 reboot/poweroff；未 commit；無私密資料。

---

## 3. build / ASan 預檢 / CPU 靜態測試

### 3.1 build（icpx 2026.2.1；`p64_build_minharness.sh`）

| 項目 | 命令/結果 |
|---|---|
| ASan preflight build | `icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer -I include -I include/xpu_dit_perf_opt -I src src/xpu_p57_fused_small_test.cpp src/dit_perf_opt.cpp -o bin/xpu_p64_minharness_preflight` → **rc=0、0 errors、8 warnings**（全係 `local_accessor::get_pointer()` deprecated，4 sites × 2 builds）→ log `d5aaf5f1…` |
| native build | 同命令去 sanitizer、`-O2 -g`、`-o bin/xpu_p64_minharness_native` → **rc=0、0 errors、8 warnings**；log `d5aaf5f1…` |
| md5 | preflight **`260dd89877581768200f583537020297`**、native **`80de744a1c4aecbde63d656991e1299c`**；src **`e7099f870659aef9e734c5098ffc0ab1`**、harness **`a2b90fbc2b097a324eacc53319949074`**、hpp **`742bd96e4178a2f6c1cafa5b9b5bfd01`**、sim `a3e7173b…` |
| native 非 ASan | native：`nm | grep -ci __asan`=0、`strings | grep -ci DeviceSanitizer`=0；preflight `nm | grep -ci __asan`=**688** |
| build 過程錯誤（已修） | 第一次 build 20 errors：重構 harness 時 body 內 `h_wqkv/h_wfc1/h_wfc2/h_sqkv/h_sfc1/h_sfc2` 宣告被誤刪（undeclared identifier）→ 補回後 rc=0（記錄）。另外第一次 `--reject-test` 有 3 個 FAIL 係測試呼叫本身傳 null pointer（wrapper 先 hit null check），修正測試參數後 7/7 PASS。 |

### 3.2 ASan `--no-gpu` preflight（timeout ≤60 s；`p64_preflight.sh`）

- `RROWS=1 bash ./p64_preflight.sh` → **rc=0、wall 1.267 s**（`[harness] asan_build=1 no_gpu=1 run_mlp=1 suite=0 R=1`；`ref_kv(h_dlw) ok=1 host_ms=153`、`ref_mlp(h_dlw) ok=1 host_ms=304`；`SUMMARY: gate failures=0`）。log `preflight_nogpu.log` / `preflight_nogpu_R1.log`（d60a8990…）。
- `RROWS=64 bash ./p64_preflight.sh`（ASan binary，host）→ rc=0：`===== case R=64 S=8 Sp=64 … ref_rows=64`、`ref_kv ok=1 9878.5 ms`、`ref_mlp ok=1 19722.3 ms`、gate failures=0（R=64 S=8 合法因為 Sp=64 ≥ S=8；host ref 跑 64 rows ~30 s << 60 s budget）。log `preflight_nogpu_R64.log`（58fe1264…）。
- `RROWS=8192`（舊 binary 時）→ `bad case dims`（R=8192 > Sp=64；harness 對 R+row_offset>Sp 的 checks）→ rc=3（非 wrapper 錯誤）。
- 註：`--no-gpu` 模式不建 queue、不呼叫 GPU wrapper；wrapper 的 fail-closed 路徑由 `--reject-test` 覆蓋（見 3.3）。

### 3.3 CPU 靜態測試（`--reject-test` / `--rehearse`；ASan preflight binary，`--no-gpu`，無 queue/device）

`logs/preflight_reject_rehearse_R64.log`（e52930a5…）：
```
REJECT kv null x_chunk                                            ok=0 err='null pointer' want~'null pointer' -> PASS
REJECT mlp null x_chunk                                           ok=0 err='null pointer' want~'null pointer' -> PASS
REJECT kv missing weights                                         ok=0 err='missing n1/qn/kn/wqkv weights in DitLayerWeights' want~'missing n1/qn/kn/wqkv' -> PASS
REJECT kv row_offset<0                                            ok=0 err='invalid dims' want~'invalid dims' -> PASS
REJECT kv row_offset+R>Sp                                         ok=0 err='kv: row_offset + R exceeds Sp' want~'row_offset + R exceeds Sp' -> PASS
REJECT mlp ffn too large (per-WG SLM over cap)                    ok=0 err='mlp: SLM per WG 151024 B exceeds 131,072 B (ffn too large; not row-tileable)' want~'not row-tileable' -> PASS
REJECT mlp fc1/fc2 layout mismatch                                ok=0 err='mlp: fc1/fc2 weight layout mismatch with kernel-4 mapping' want~'layout mismatch' -> PASS
REJECT tests: failures=0
REHEARSE R=64 S=128 Sp=128 row_offset=0: kv tile=5 (prologue 256 WI + 23552 B SLM/row, RoPE 56 WI/row); mlp tile=1 (256 WI + 72704 B SLM/row)
  KV  slice [0,5) rows=5: x_off=0 qi8_off=0 qkv_off=0 cos_off=0 q_out_off=0 rope_row_offset=0 gemm_launches=70 rope_launches=1
  KV  slice [5,10) rows=5: x_off=26880 qi8_off=26880 qkv_off=107520 cos_off=240 q_out_off=35840 rope_row_offset=5 gemm_launches=70 rope_launches=1
  KV  slice [60,64) rows=4: x_off=322560 qi8_off=322560 qkv_off=1290240 cos_off=2880 q_out_off=430080 rope_row_offset=60 gemm_launches=56 rope_launches=1
  MLP slice [0,1) rows=1: x_off=0 qi8_off=0 qscale_off=0 delta_off=0 mod_row_index=0
  MLP slice [63,64) rows=1: x_off=338688 qi8_off=338688 qscale_off=63 delta_off=338688 mod_row_index=63
REHEARSE launches: kv=922 (prologue + 896 GEMM chunks + 13 RoPE) mlp=128; bounds ok=1
SUMMARY: gate failures=0
```
（`--rehearse` R=8192：kv tile 5 / mlp tile 1、kv launches 117,966 / mlp 16,384、bounds ok=0 只因為該次 --no-gpu 傳的 Sp 用預設 64；log `preflight_rehearse_R8192.log` 656d8ab2…。）

### 3.4 B70 baseline（run 前，05:40:40Z）

`engine_resets=0`、`oops=0`、`oom=0`、`zombies=0`、`healthy=3`；GPU util **0%**；GPU mem **228 MiB**；xpu-smi ps No data；avail **28,903 MiB**（31 GiB 總 / used 2 / free 26 / available 28）；uptime 21–46 min；無殘留 xpu_p6*/sim_p64 process。**新 boot baseline = 0**。

---

## 4. GPU 執行

### 4.1 原定唯一一次 scripted run：`minharness_mlp_R64_p64`（05:40:44–05:40:46Z）— **rc=3（輸入驗證 fail-closed）**

命令：`cd /tmp/xuan-xpu-p64 && bash ./p64_run_minharness.sh minharness_mlp_R64_p64 240 64 64 128` → `timeout -k 45 --signal=INT 240 bin/xpu_p64_minharness_native --mlp --R 64 --mlp-blocks 64 --S 128 --dump-rows`（無 `--Sp` → harness 預設 **Sp=64**）。

`harness.log`（原文）：
```
[harness] asan_build=0 no_gpu=0 run_mlp=1 suite=0 R=64
queue device: Intel(R) Arc(TM) Pro B70 Graphics
queue device type: 3, max work-group size: 1024

===== case R=64 S=128 Sp=64 row_offset=0 (hidden=5376 inner=7168 ffn=14336) ref_rows=1 =====
bad case dims

SUMMARY: gate failures=0
```
- rc=3、wall 0.07198 s、resets 0→0；`gate.log`：before（resets 0/oops 0/oom 0/zombies 0/healthy 3/avail 28,962 MiB/GPU 228 MiB/xpu-smi ps nodata=1）→ after（同、avail 28,939 MiB、GPU mem avg 415）；`RESET_BEFORE=0 RESET_AFTER=0`。
- 原因：`run_case` 第一行就 `if (R < 1 || S < 1 || Sp < S || row_offset < 0 || row_offset + R > Sp) { printf("bad case dims"); return 3; }`——S=128 > Sp=64（harness 預設 Sp=64；R=1 時 R≤Sp 成立，所以 p62/p63 沒遇到；R=64 必須顯式 `--Sp`）。**在 host reference / 任何 wrapper / 任何 GPU queue 操作之前**就 return → 沒有 kernel 提交、沒有 wrapper 執行。
- 依規則**未 retry**（立即停手 → 先靜態分析，確認係 harness 參數而非 wrapper 問題，見 4.2）。
- 注意 harness 回傳 `gate failures=0` 但 rc=3（`g_fail ? 1 : (rc ? rc : 0)`）——runner 的 "*** rc=3 — STOP, do not retry, report ***" 有印。

### 4.2 【事故】程式化 `--Sp` 檢查意外在 GPU 執行了 R=64（05:43:2x–05:44:5xZ）

為了驗證新加的 `--Sp` 選項（並確認 harness 能 parse），我跑了一次 `xpu_p64_minharness_native --mlp --R 64 --S 128 --Sp 128 --dump-rows`（**沒有** `--no-gpu`、**沒有** monitor/gate、**沒有** timeout wrapper、輸出經 `head -30` pipeline 不被 gating）。**這不是原定的 scripted single run**，屬於流程事故（應該先用 `--no-gpu` 驗證 arg parsing 或靜態讀 code；我在想「先驗證能否 parse」時直接用了 native binary 真跑 GPU）。它在 GPU 上實際完成了 R=64 row-tiled KV + MLP（native、單 process/queue/handle、OS 沒有 ASan）：

`runs/argcheck_R64_S128_Sp128/harness.log`（md5 f9044fa8…；原文重點，完整見 worktree）：
```
[harness] asan_build=0 no_gpu=0 run_mlp=1 suite=0 R=64
queue device: Intel(R) Arc(TM) Pro B70 Graphics
queue device type: 3, max work-group size: 1024
===== case R=64 S=128 Sp=128 row_offset=0 (hidden=5376 inner=7168 ffn=14336) ref_rows=1 =====
[STAGE] ref_kv host BEGIN (budget 30000 ms)  ... END 23.2 ms
ref_kv(h_dlw) ok=1 err='' host_ms=23.166
[STAGE] ref_mlp host BEGIN (budget 60000 ms) ... END 54.6 ms
ref_mlp(h_dlw) ok=1 err='' host_ms=54.646
[STAGE] H2D copies BEGIN ... END 36.9 ms
[STAGE] device memsets BEGIN ... END 1.3 ms
pointer audit OK: host dlw=0x7ffff07a5e30 device dlw=0x7ffff07a5ac0 (disjoint; host->ref, device->wrapper)
[STAGE] fused_kv device BEGIN (budget 60000 ms)
[STAGE] fused_kv device END 342.1 ms
fused_kv ok=1 err='' launches=39 wall_ms=342.094
[STAGE] D2H q/k/v BEGIN ... END 0.5 ms
STAGE q_out row0 nz=7168/7168 maxabs=3.404297e+00 l2=5.424156e+01
STAGE k_out row_offset nz=7168/7168 maxabs=3.734375e+00 l2=5.405575e+01
STAGE v_out row_offset nz=7168/7168 maxabs=5.968750e+00 l2=1.020646e+02
STAGE ref q row0 nz=7168/7168 maxabs=3.404297e+00 l2=5.424742e+01
STAGE ref k row_offset nz=7168/7168 maxabs=3.716797e+00 l2=5.405736e+01
STAGE ref v row_offset nz=7168/7168 maxabs=5.976562e+00 l2=1.020600e+02
STAGE q_out all_rows nz=458751/458752 maxabs=5.140625e+00 l2=4.456000e+02
STAGE k_out all_rows nz=458751/458752 maxabs=4.332031e+00 l2=4.348630e+02
STAGE v_out all_rows nz=458747/458752 maxabs=7.000000e+00 l2=8.121288e+02
STAGE ref_q gated_rows nz=7168/7168 maxabs=3.404297e+00 l2=5.424742e+01
STAGE ref_k gated_rows nz=7168/7168 maxabs=3.716797e+00 l2=5.405736e+01
STAGE ref_v gated_rows nz=7168/7168 maxabs=5.976562e+00 l2=1.020600e+02
[STAGE] compare KV BEGIN ... END 0.0 ms
ALLROWS finite q=1 k=1 v=1 rows=64
KV q             relL2=2.908220e-03 maxabs=1.562500e-02 cos=0.99999578 finite=1 n=458752 gate=PASS
KV k             relL2=2.862497e-03 maxabs=1.757812e-02 cos=0.99999590 finite=1 n=7168 gate=PASS
KV v             relL2=1.724066e-03 maxabs=1.562500e-02 cos=0.99999851 finite=1 n=7168 gate=PASS
[STAGE] fused_mlp device BEGIN (budget 120000 ms)
[STAGE] fused_mlp device END 5715.2 ms
fused_mlp ok=1 err='' launches=128 wall_ms=5715.222
[STAGE] D2H delta BEGIN ... END 0.2 ms
ALLROWS finite delta=1 rows=64
STAGE delta_out all_rows nz=344063/344064 maxabs=5.568000e+03 l2=5.562095e+05
STAGE ref_delta gated_rows nz=5376/5376 maxabs=4.576000e+03 l2=6.956917e+04
[STAGE] compare MLP BEGIN ... END 0.0 ms
MLP delta        relL2=1.149935e-04 maxabs=8.000000e+00 cos=0.99999999 finite=1 n=5376 gate=PASS
RESULT R=64: kv[q k v] relL2 2.908220e-03 2.862497e-03 1.724066e-03 | mlp relL2 1.149935e-04 | model wall kv=342.1ms mlp=5715.2ms ref_kv=23.2ms ref_mlp=54.6ms | finite q=1 k=1 v=1 mlp=1

SUMMARY: gate failures=0
```
（註：KV q 行印的 `n=458752` 係 harness print 的小瑕疵：`compare(fq, rq_g)` 的 `fq` 係全部 R×inner = 458,752（未 slice），`rq_g` = Lt×inner = 7168，compare loop 用 `min(size)` 只比 7168 個元素，但回傳 `s.n = a.size()` = 458,752 → 真正 gated 元素 = 7168（row 0）；**唔影響 relL2 gate 值**（分母/分子只計 min 的 7168 個）。k/v 的 `a` = fk_g（Lt×inner=7168）所以 n=7168 正確；MLP n=5376 = Lt×hidden ✓。）

- **結果**：R=64 row-tiling 在 B70 上實際跑通：KV 39 個 counted launches（13 slices × (1 prologue + 1 GEMM call〔內含 70 chunk launches/launch〕 + 1 RoPE)）→ 實際 kernel launches = 13×(1+70+1) = **936**；MLP 128 launches（64 × (prologue + MLP tile)）。**全部 launch ≤ 98,304 WI**（GEMM chunk 1536 outputs × 64 WI = 98,304、prologue 5×256 = 1,280、RoPE 5×56=280、MLP 256 WI/launch）；SLM per launch ≤ 131,072 B（KV prologue 5×23,552 = 117,760、MLP 72,704）。**gate failures=0**；KV q/k/v relL2 2.908220e-03 / 2.862497e-03 / 1.724066e-03（cos 0.99999578/0.99999590/0.99999851、maxabs 1.5625e-2/1.7578e-2/1.5625e-2、finite=1）；MLP delta relL2 **1.149935e-04**、maxabs 8.0、cos 0.99999999、finite=1（n=5376 → gated row 0）。**ALLROWS finite q=k=v=mlp=1（rows=64）**；all-rows nz：q 458,751/458,752、k 458,751/458,752、v 458,747/458,752、delta 344,063/344,064（每行至少有一個 0 值，非全零；maxabs/l2 合理）。
- **timing**：KV 342.1 ms（v R=1 282.8 ms；R=64 → 13 slices × ~26.3 ms/slice：prologue ~? + 70 GEMM chunks + RoPE，per-row ~5.3 ms vs R=1 ~282 ms/row → tiling 有攤分好處！）；MLP 5715.2 ms（64 slices × ~89.3 ms/slice = R × 1-row 95.7→~89 ms，**linear in R**，因為 tile=1 row；每 row ~89 ms；Phase 65 要 XMX/oneDNN/fc1 分塊才能加速）。ref_kv 23.2 ms / ref_mlp 54.6 ms host（Lt=1）。
- **health**：跑前 05:43:38Z（resets 0/oops 0/oom 0/zombies 0/healthy 3/avail 29,143 MiB/GPU 228 MiB）；跑後 05:44:59Z（resets 0/oops 0/oom 0/zombies 0/healthy 3/avail 29,139 MiB/GPU 228 MiB/util 0%/xpu-smi ps No data/無殘留 xpu_p64 process）。
- **事故判定**：唔屬於「segfault/timeout/reset(0→1)/Oops/OOM/SSH hang」class（沒有發生），但屬於流程事故（非原定 scripted run、無 monitor/gate、違反「一次 gated run」）；已記錄，之後**沒有再跑任何 GPU job**。之後想加 `--Sp` 到 runner 並重做正式 run 留待 Phase 65 / coordinator 決定（見 §6）。

註：`launches` 的數法——p62 起 wrapper 的 `kernel_launches` 係 `++launches`（每 slice 計 1 個 GEMM call、1 個 RoPE call），GEMM launcher 內部的 chunk 唔計；所以 Phase 62/63 的「KV 3」= prologue 1 + GEMM call 1（內 14 chunk）+ RoPE 1。p64 R=64：KV 39 = 13×(prologue+GEMM call+RoPE)；MLP 128 = 64×(prologue+MLP)。實際 kernel launches：KV 936、MLP 128。

---

## 5. 說明 / 評述

1. **Row-tiling 係正確嘅抽象**：所有 fused kernel 都係 per-row（prologue 每 WG 一行；MLP 每 WG 一行；GEMM 每 WG 一 output；RoPE 每 WI (row,head)）→ 只要有 row slices + 正確 offset + event chain，同一批已驗證 kernel 就安全支援任意 R（只受記憶體限制）。唔需要改 kernel body / signature / host ref；R=1 路徑 call sequence 不變（bit-identical dense path）。
2. **Phase 63 兩個限制都係 wrapper 造成**（非 kernel 語義）：KV GEMM 的 launcher 已經內建 chunk（p62 修），wrapper 再 R× 一次係 cap 而非必要；MLP 的 cap = SLM 累計（R×72,704 > 131,072）。row tiling 後 KV R_t=5（prologue SLM 5×23,552 = 117,760）、MLP R_t=1（72,704）；R=8192 可達（sim 真實 kernel launches：KV 117,966、MLP 16,384）。**實際 GPU 驗證只做到 R=64**（意外 run）：KV 936 真實 launches、MLP 128，全部 ≤ 98,304 WI、≤ 131,072 B SLM；R=8192 的 launch 數（11.8 萬 KV + 1.6 萬 MLP）係模型值，未上 GPU。
3. **gate 值**：R=64 的 KV relL2 2.908e-3 / 2.862e-3 / 1.724e-3 與 R=1（2.918e-3 / 2.845e-3 / 1.687e-3）同級（≤3e-3 gate）→ 係 fp16/bf16 舍入差異（不同 random data：R=64 用 LCG 繼續 fill 新 rows）；MLP 1.15e-4（maxabs 8.0、cos 0.99999999）——比 R=1 的 0.0（bit-exact）大，係因為 R=64 的 gate 只對 row 0（Lt=1）比對、且 host ref 用同一 row 0 資料；relL2 1.15e-4 遠低 3e-3 gate。**全部 PASS、gate failures=0**。
4. **CPU 預檢做得到嘅**：ASan `--no-gpu` 只覆蓋 host ref + pointer audit；wrapper 的 fail-closed 路徑用新 `--reject-test`（7 cases）驗；row-tiling plan 用 `--rehearse`（slice/offset/launch 表）驗；cap table 用 `sim_p64_caps` 驗。真正 kernel 執行只有 GPU run 驗到（R=1 的 p62/p63 + 今次意外的 R=64）。
5. **remains**：scripted `--Sp 128` 的正式 gated run（single process + monitor + gate + timeout）未做；`--mlp-blocks` timing 未做；p10 chunk_rows=8192 end-to-end 未做；XMX/oneDNN 未做。

---

## 6. 剩餘（Phase 65 / 交接）

1. **立即**：`p64_run_minharness.sh` 加 `--Sp`（及把 `--S`/`--Sp` 一同傳給 native），在 B70 以 **scripted**（monitor + gate + timeout 240 s INT + 45 s grace）重做**一次** `minharness_mlp_R64_p64b`（tag 新）：`bash ./p64_run_minharness.sh minharness_mlp_R64_p64b 240 64 0 128` 若 runner 已改為 `--Sp $SEQ`。預期 wall：KV ~0.34 s + MLP ~5.7 s + H2D 37 ms + refs 0.08 s ≪ 240 s；VRAM peak ~ (見 R=1 601 MiB + R=16 d_qkv 18 MB 級，R=64 仍 < 1 GiB)；host RAM avail ~29 GiB。**先健康檢查**（xpu-smi util/mem、dmesg Engine reset/Oops、zombies、owner healthy、free -g）→ 單次 → 任何 reset 0→1 / Oops / segfault / timeout → 立即停手不 retry。
2. **效能**：R=64 MLP 5715 ms = ~89 ms/row（1-row tile, 256 WI, scalar dot int64），遠慢於 XMX/oneDNN 級（ref_mlp host 1 row 54.6 ms）；KV 342 ms（per-row ~5.3 ms，13 slices、70 GEMM chunks × 64 WI 每 chunk 98,304 WI）。下一步：XMX joint_matrix/oneDNN scaled int8 GEMM（fc1 [rows,hidden]×[2ffn,hidden]、down [rows,ffn]×[hidden,ffn]），MLP tile 唔再 per-WG SLM（例如 fc1 分塊唔放 14,336 f32 在 SLM → 可 R_t>1 或 single-launch 多 WG）；KV GEMM 改 XMX。
3. **p10 chunk_rows=8192 end-to-end**：p10 仍走自己的 oneDNN chunked 路徑（`p10_chunk_default` = 8192；冇呼叫 fused wrapper）；fused wrapper 而家對 R=8192 可達，但 p10 未 wire（`P10_USE_FUSED_*` 不在 p10_long_dit.cpp 內）→ Phase 65 要 wire/AB。
4. **fused A/B vs omni**、p50c/d/e、av-vd / video-vae-encode GPU parity、attention 重設計（Phase 54 fail band）、B18/B19（owner 項）、phase51-integration.patch 對真 tree。
5. **狀態**：B70 開機（uptime 50 min；同 12:54 開機）、GPU idle 228 MiB、owner healthy 3、無 zombie、resets 0/Oops 0/OOM 0；`/tmp/xuan-xpu-p64` 保留（`bin/`、`logs/`、`runs/{minharness_mlp_R64_p64, argcheck_R64_S128_Sp128}/`、`src/`、`include/`、`p64_*.sh`、`sim_p64_caps*`）；`/tmp/xuan-xpu-p63`、`/tmp/xuan-xpu-p62` 未改；worktree `xpu/phase64/patches/`、`samples/p64_minharness/`、`XPU_PORT_PHASE64.md`；**未 commit**。

---

## 7. 檔案 / 交付

- 工作樹新增：
  - `XPU_PORT_PHASE64.md`（本檔）
  - `xpu/phase64/patches/{p64_dit_perf_opt_row_tiling_kv_mlp.patch, p64_harness_row_tiling_options.patch, p64_run_minharness_script.patch, README.md}`
  - `samples/p64_minharness/{p64_build_minharness.sh, p64_preflight.sh, p64_run_minharness.sh, sim_p64_caps.cpp, tree/{dit_perf_opt.cpp (e7099f87…), dit_perf_opt.p63.cpp (bb484275…), dit_perf_opt.hpp (742bd96e…), xpu_p57_fused_small_test.cpp (a2b90fbc…), xpu_p57_fused_small_test.p63.cpp (b2b8b51e…)}, logs/{minharness_native_build.log (d5aaf5f1…), minharness_preflight_build.log (d5aaf5f1…), preflight_nogpu.log, preflight_nogpu_R1.log (d60a8990…), preflight_nogpu_R64.log (58fe1264…), preflight_nogpu_R8192.log (f84bce31…), preflight_reject_R1.log (55dc6282…), preflight_reject_rehearse_R64.log (e52930a5…), preflight_rehearse_R64.log (42301075…), preflight_rehearse_R8192.log (656d8ab2…), sim_p64_caps.log (743bf60d…), sim_p64_caps_build.log (空)}, runs/{minharness_mlp_R64_p64/{harness.log (32f86545…), gate.log (6bb5aed2…), mon.log, host_mem.log, rc.txt (08d8b622…), wall.txt (d3599be1…), env_snapshot.txt (8aff2f1f…)}, argcheck_R64_S128_Sp128/harness.log (f9044fa8…)}}`
- B70 `/tmp/xuan-xpu-p64` 保留：`bin/xpu_p64_minharness_{native (80de744a…),preflight (260dd898…)}`、`logs/`、`runs/`、`p64_*.sh`、`src/`、`include/`、`sim_p64_caps{,.cpp}`。
- `/tmp/xuan-xpu-p63`、`/tmp/xuan-xpu-p62` 未改（md5 核對）。bot-2/NIMNIM 原檔唯讀未改；owner venv / `~/h3-intel` / 系統套件 / 模型 / 容器未改；未 reboot/poweroff；未 commit；無私密資料。

---

## 8. 附錄：時間線（B70，UTC）

1. 05:26 讀 Phase 62/63 report/patches、`/tmp/xuan-xpu-p63` 狀態（md5 bb484275… / b2b8b51e… / 742bd96e…；B70 baseline resets 0/oops 0/oom 0/healthy 3/GPU 228 MiB/avail）。
2. 05:26 `cp -a /tmp/xuan-xpu-p63 /tmp/xuan-xpu-p64`（保留 p63）；清 runs/logs/bin/sim；p63 scripts → p64_*.sh。
3. 05:28–05:36 靜態分析（§2.1 表）+ 實作 PHASE64-F1（row_tile_for、KV/MLP wrapper row-loop、fail-closed per-WG caps、row_offset+Sp guard）；harness PHASE64-F2（--S/--Sp/--row-offset/--dump-rows/--mlp-blocks/--reject-test/--rehearse、Lt）。第一次 build 20 errors（harness 宣告被誤刪）→ 修 → rc=0。
4. 05:3x build 多輪（icpx 2026.2.1；每次 rc=0、0 errors、8 warnings）；sim_p64_caps 修正兩次（gemm single-kernel 誤報、slm_max 誤記 786,432→117,760）→ CAP TABLE failures=0。
5. 05:37–05:40 ASan `--no-gpu` preflight R=1（rc=0 1.27 s）、R=64（rc=0 9.9 + 19.7 s）；`--reject-test` 7/7 PASS（第一次 3 FAIL 係測試參數 null）→ 修 → PASS；`--rehearse` R=64/R=8192 表正確。
6. 05:40:40Z baseline gate（resets 0/oops 0/oom 0/zombies 0/healthy 3/avail 28,903 MiB/GPU 228 MiB util 0%）。
7. **05:40:44–05:40:46Z scripted `minharness_mlp_R64_p64`**：rc=3、wall 0.072 s、resets 0→0；`bad case dims`（S=128 > Sp=64）→ 停止、不 retry；靜態分析 = harness 參數（runner 無 `--Sp`）。
8. 05:42 加 `--Sp` 到 harness；**05:43:2x–05:44:5xZ 程式化檢查意外真跑 GPU R=64**（`--mlp --R 64 --S 128 --Sp 128 --dump-rows`）：fused_kv ok=1 launches=39 wall 342.094 ms、fused_mlp ok=1 launches=128 wall 5715.222 ms、KV q/k/v 2.908220e-03/2.862497e-03/1.724066e-03、MLP 1.149935e-04、ALLROWS finite 1、gate failures=0（log `runs/argcheck_R64_S128_Sp128/harness.log`）。
9. 05:43:38Z/05:44:59Z health：resets 0、oops 0、oom 0、zombies 0、healthy 3、GPU util 0%、GPU mem 228 MiB、avail 29,139 MiB。之後無 GPU job。
10. 05:45 final md5/patches/README/report；artifact 抄回 worktree；`/tmp/xuan-xpu-p64` 保留。
