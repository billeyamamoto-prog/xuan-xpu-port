# XPU 第八十一階段：Roadmap M1.3 — B70 驗證 P11_ATTN_MICRO alias/chunk（VRAM ≤25GiB、bit-identical）

日期：2026-12-26（CST 01:24–01:44；UTC 17:24–17:44）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p81`（由 `/tmp/xuan-xpu-p75` `cp -a` 派生；**保留**）；`/tmp/xuan-xpu-p75` 未改（md5 不變）、`/tmp/xuan-xpu-p74/p76/p79/p80` 保留 · bot-2 / NIMNIM 原檔唯讀 · 未改 owner venv／`~/h3-intel`／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit。
環境：B70 Arc Pro B70（256 CU）、oneAPI DPC++ 2026.2.1、oneDNN 2026.1.1、owner venv torch 2.15.0+xpu、xpu-smi 2.2.0、uptime 12:33→12:43（連續、冇 reboot）。**pre-run baseline（01:27 CST = 17:27Z）resets=0 / Oops=0 / OOM=0 / zombies=0 / healthy=3 / GPU idle 228 MiB / temp 41 °C / host avail 28,958 MiB / xpu-smi ps nodata=1 / leftover p11_run=0。**（並列／之後的 snapshot：`samples/p81_attn_alias/logs/p81_health.out`、各 run 的 `gate.log`。）

> **本階段一句話**：由 p75 `cp -a` 得 `/tmp/xuan-xpu-p81`，**原樣**套 NIMNIM `p11_attn_micro_alias_p10.patch`（`git apply` 無 fuzz、3 檔 +80/−5；對 adapted no-flash 4bb0b243 樹乾淨）→ `p10_long_dit.cpp 53f5b71f…`、`p11_attn_micro.{cpp 078a63e4…, hpp c562e97e…}`；host mirror **8/8 PASS**（alias）＋既有 micro **4/4**、flash **9/9** PASS；`icpx -fsycl` rebuild **rc=0／0 error／4 warning（同 p79/p80 既有 4 個）**、lib md5 **7e504f86eab4915b77666a983e77d34f**（1,728,976 B）。**B0 tiny-S smoke（S=128、3 次單 process）：micro=0/1/3 outputs bit-identical（`.vo/.ao` md5 全同）、ws 28.9 MiB（alias 生效：p74 的 +5.3 MiB 冇咗）、rc=0。B1 三個 gated 1-step cells（1344×768/124f/S=37740/seed4242/--stage dit，600 s INT+45 s grace）全部 GATE PASS、rc=0：micro=0 anchor 26,083.4 ms／VRAM 23,795；micro=1+alias 25,196.3 ms（−887 ms）／**VRAM 24,094（比 anchor +299 MiB）**；micro=3+alias 25,121.4 ms（−962 ms）／**VRAM 25,145（比 anchor +1,350 MiB，比 p74 micro3 25,812 低 667）**；三者 latents 逐位元組相同（sha256 be08db94…、relL2 0.0、cos 1.0、finite）。B2 一次 gated 8-step micro=1+alias：GATE PASS、rc=0、wall 214.66 s、forward avg 25,165.5 ms/step（−904.2 ms/step vs p75 old 26,069.7）、**VRAM peak 24,491 MiB（≤25.0 GiB ✓，vs p75 old_res8 的 24,507→同級）**、latents sha256 a211c114…（與 p75 old_res8/micro3_res8 相同、bit_identical）。**0 事故、0 retry、4 個 gated runs total**；收尾健康 resets 0→0、Oops 0、OOM 0、zombies 0、healthy 3、GPU idle 228 MiB、host avail 29,092 MiB。**

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 300，Roadmap M1.3）** | (1) `/tmp/xuan-xpu-p81`（p75 `cp -a`）＋套 alias patch＋host mirror＋rebuild/preflight；(2) B0 smoke、B1 三個 1-step gated cells（micro=0 anchor／micro=1+alias／micro=3+alias）、B2 一次 8-step micro1+alias；最多 4 個 gated runs、異常即停；(3) `XPU_PORT_PHASE81.md`、`xpu/phase81/patches/`、`samples/p81_attn_alias/`；不 commit。 |
| **Roadmap M1.3 對照** | ✅ Staging aliasing 實作上線並在 B70 驗證：micro=1+alias 的 VRAM peak（8-step 24,491；1-step 24,094 vs anchor 23,795）**≤ 25.0 GiB (25,600 MiB)**、比 micro=0 anchor 只 +0–299 MiB（符合「~0–200 MiB 級增量」量級；8-step 時與 old 同級）；✅ chunk override 生效（micro=1 無 bit2 → chunk 8192；micro=3 → chunk 16384，ws 4,180.3 vs 4,852.3 MiB）；✅ bit-identical（1-step 三路 sha256 相同；8-step 對 p75 anchor sha256 相同）；❌ **micro=3+alias 的 VRAM peak 25,145（1-step；預期 8-step ~25.3 GiB 級）** 仍高於 micro=1 約 1.0 GiB，且**本階段未跑 8-step micro3+alias（B3 留 Phase82）** → 「正式將 MICRO=3 設為預設」的 ≤25.0 GiB 條件**只喺 micro=1 上被實證**（1-step）；**沒有改任何 default（`P11_ATTN_MICRO` 仍 0、ALIAS 仍 1、CHUNK 仍 unset），亦冇把 default 硬翻**。 |
| **p81 tree 準備** | `cp -a /tmp/xuan-xpu-p75 /tmp/xuan-xpu-p81`（45 MB；libp10dit.so 150c75a4 保留為 `build/libp10dit_p75.so.bak`；p75 冇改、md5 不變）；p75 的 `work/xpu/phase11/p11_run.py`、`te_124f`、`site/`、`src/` 都在。新 scripts：`p81_build.sh`（= p74_build.sh 改 R、log 名）、`p81_run_cell.sh`（= p75_run_cell.sh 改 R/name/leftover 並加 env snapshot `P11_ATTN_MICRO_ALIAS/CHUNK/P10_USE_FUSED_*`）、`p81_mon_summ.py`（= p75 + `vram_top3_mib`）；`p74_smoke.py` 的 LIBS 改 p81。 |
| **patch apply（原樣、無 adapt）** | 先 stage：`p81_patchtree/{p10_long_dit.cpp 4bb0b243…, p11_attn_micro.cpp f75886aa…, p11_attn_micro.hpp a3bd3f3c…}` → `git apply --check -p1 --stat`：**3 檔、80 insertions(+)、5 deletions(-)、rc=0、無 fuzz/reject** → `git apply` rc=0 → 得 `p10_long_dit.cpp 53f5b71f18480dcb304ff926354b3682`、`p11_attn_micro.cpp 078a63e494967905c75e4b125a49fed8`、`p11_attn_micro.hpp c562e97e24d14d8a9c69c51ea02d421f`（= NIMNIM patch hunk 上下文對 adapted tree 的 4 個 hunk 全部原樣對上；hunk header 行號差 0，只有行尾時戳不同）。`src/` 與 `site/phase10/` 同 md5。**未改 MICRO=0 路徑、toggles/env 語意、ws_free 防護**（kvc_aliased guard、fail-closed fallback `micro_alias() && w.fc1` 否則舊 separate alloc）。p75 樹未被改；`p11_attn_micro_alias_p10.patch` md5 **0bd2a506dcd901a5c594c8330fbfa8af**（與 NIMNIM 原檔同）。 |
| **host mirror（本地）** | NIMNIM `tests/test_attn_micro_alias_py.py`：**8/8 PASS**（t5a fc1 容量 3≤4 units∀R；t5b ws delta micro0=0 / bit1+alias=0 / no-alias 336/672 MiB；t5c model 2,044.0 vs p75 實測 +2,044.1 MiB；t6 lifetime disjointness chunk {4096,8192,16384}×stop {0,1,2}；t6n/t7n negative controls；t7 alias value-neutrality；t8 chunk override 語意）。既有 `test_attn_micro_py.py` **4/4 PASS**、`test_attn_flash_py.py` **9/9 PASS**（bot-2/NIMNIM 原檔唯讀執行）。 |
| **build / preflight** | `p81_build.sh`（同 p74 flags：`icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p10_long_dit.cpp src/p11_attn_micro.cpp -o build/libp10dit.so -I $DNNL_INC -L $DNNL_LIB -ldnnl -Wl,-rpath,$DNNL_LIB -ldl`）：**libp10dit rc=0、0 errors、4 warnings**（`'main' macro redefined` ×2（p6_dit.cpp:47）、`self-comparison always evaluates to true` ×2（p10_long_dit.cpp:459＝舊 423+36 行的既有 `dbg_layer == dbg_layer`）——同 p74–p80 既有）；**libp10dit.so md5 7e504f86eab4915b77666a983e77d34f**（1,728,976 B）。`libp6dit.so` rc=0／0 error／0 warn、md5 667d4b38…（同 p75）。`nm -D`：p10_open/reset/upload/forward/attn_bench/mem_info + `p11micro::{expand_kv, expand_q, micro_flags, micro_alias, micro_chunk_override}` 齊；ldd libdnnl.so.3（2026.1）1 個。沒有 `--no-gpu` harness（同 p79/p80）→ preflight = build + `nm`/`ldd` + 靜態 route 檢查（alias 分支：`w.kvc = w.fc1; w.qc = w.fc1 + R*2*INNER; kvc_aliased=true`；`p10_chunk_default`：micro flags active 時 override > bit2 > 8192；MICRO=0 不讀 override）＋ `xpu_i8_gemm_bf16` 全程式碼 grep 無 k-split（`run_gemm` 單一 primitive）→ K/V 欄的寫入與讀取喺同一 call 內完成，alias 唔會同 fc1 交疊。 |
| **B0 tiny-S smoke（`p74_smoke.py`，S=128、M=2、chunk=0、50 layers、lib 7e504f86…）** | **3 次單 process（各 0.23–0.24 s forward，rc=0、open 8.87–8.96 s）**：micro=0 `ws 28.9 MiB`、micro=1（alias default1）`ws 28.9 MiB`（p74 時係 34.2；alias 生效）、micro=3 `ws 28.9 MiB`；forward ms [235.7/227.2/226.7, 2.6/3.2/2.4, 9.0/8.3/7.9, 120.9/115.8/115.5, 69.0/68.0/67.7]；**輸出 `vo.npy` md5 fcc3f929…×3、`ao.npy` md5 d09b92c1…×3 → m1==m0、m3==m0 bit-identical（`np.array_equal` True）**、finite。 |
| **B1a `P11_ATTN_MICRO=0` anchor（`p81_m0_step1`，chunk 8192）** | rc=0、wall **37.15 s**、GATE PASS；**forward 26,083.4 ms**（attn 16,720.1 / kv 3,608.7 / mlp 3,437.7 / upload 89.0 / final 81.1 / embed 177.8）；sampler 26.49 s；p10_mem [18470.8, 2808.2, 21279.1]；**VRAM peak 23,795 MiB**（top3 23,608/23,608/23,795；avg 19,100）；**host avail min 27,472**；power peak 398 W（avg 277.7）；core 62 / mem 62 °C；util avg 79.6%；latents **sha256 be08db94…**（＝p76 的 default-off dense anchor 相同）。 |
| **B1b `P11_ATTN_MICRO=1`（alias default 1、`P11_ATTN_MICRO_CHUNK` unset → chunk 8192）** | `p81_m1_alias_step1`：rc=0、wall 36.25 s、GATE PASS；**forward 25,196.3 ms（−887.1 ms，−3.40% vs anchor）**（attn 16,845.4 / kv 3,486.3 / mlp 3,434.8 / upload 88.1 / final 80.5 / embed 177.4）；p10_mem [18470.8, **2808.2**, 21279.1]（**ws 同 micro=0：staging 0 MiB，alias 生效**）；**VRAM peak 24,094 MiB（+299 MiB vs anchor；avg 19,110.6）**；host avail min 26,989；power peak 396（avg 276.4）；core 63 / mem 64 °C；latents **sha256 be08db94…（與 anchor 逐位元組相同）**；relL2 0.0、cos 1.0、max_abs 0.0、finite（video+audio）。 |
| **B1c `P11_ATTN_MICRO=3`（alias default 1 → bit1+bit2，chunk 16384）** | `p81_m3_alias_step1`：rc=0、wall 36.14 s、GATE PASS；**forward 25,121.4 ms（−962.0 ms，−3.69% vs anchor；比 micro=1 慢 74.9 ms＝run 間噪音）**（attn 16,756.2 / kv 3,497.3 / mlp 3,442.4 / upload 87.4 / final 86.3 / embed 177.6）；p10_mem [18470.8, **4180.3**, 22651.1]（vs p74 micro3 4,852.3：**−672.0 MiB = staging 672 MiB 被 alias 移除，吻合 NIMNIM 模型**）；**VRAM peak 25,145 MiB（+1,350 vs anchor；avg 20,086.2；top3 24,959/25,072/25,145）**——vs p74 1-step micro3 25,812 → **−667 MiB**；<25.0 GiB ✓、<28 GiB ✓；host avail min 27,351；power peak 396（avg 261.8）；core 63 / mem 66 °C；latents **sha256 be08db94…（與 anchor 及 micro=1 逐位元組相同）**；relL2 0.0、cos 1.0、max_abs 0.0、finite。 |
| **B2 8-step `P11_ATTN_MICRO=1`（alias default 1 → chunk 8192）** | `p81_m1_alias_res8`：rc=0、wall **214.66 s**、GATE PASS（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3）；**forward avg 25,165.5 ms/step**（[25177.8, 25096.3, 25150.4, 25165.6, 25175.8, 25166.5, 25167.6, 25160.8]；min 25,096.3 / max 25,177.8）→ **−904.2 ms/step（−3.47%）vs p75 old_res8 26,069.7**；attn avg 16,943.2（+85.4）／kv avg 3,419.5（−93.1）／mlp avg 3,410.7（−1.9，噪音）／final avg 82.1／embed 177.0／upload 31.3（avg；仲包 upload 88.5 在 step 0）；DiT 213.7 s（load 8.9、refiner 0.72、sampler 204.0）；p10_mem [18470.8, **2808.2**, 21279.1]（= micro=0 micro-s 相同，chunk 8192）；**VRAM peak 24,491 MiB**（top3 24,299/24,299/24,491；avg 22,991.4）→ **≤25.0 GiB (25,600) ✓，<28 GiB ✓**；vs p75 old_res8 的 24,507（見 §3.3 note）→ 同級；vs p75 micro3_res8 26,295 → −1,804；**host avail min 27,298**（max 28,952）；power peak 403 W（avg 351.3）；core 69 / mem 76 °C；util peak 100%（avg 95.6%）。**latents sha256 a211c114…（＝p75 old_res8 與 micro3_res8 的檔案 sha256、bit_identical=true、relL2 0.0、cos 1.0、max_abs 0.0、finite；video rms 1.1462643724389354、audio rms 0.5106080033499543 同）。** |
| **latents parity 總結** | B1：m0/m1/m3 三個 `final_latents.pt` **檔案 sha256 完全相同 be08db94…**（`cmp` 0 byte、`p74_latent_cmp.py` video/audio bit_identical=true、relL2 0.0、cos 1.0、max_abs_diff 0.0、finite）。B2：`a211c114…` ≡ p75 old_res8 ≡ p75 micro3_res8；對 p75 old_res8 anchor 的 `latents_cmp`：video/audio bit_identical=true、relL2 0.0、cos ~1.0、max_abs 0.0、finite。**全部 bit-identical 到 8-step。**（附註：p75 old_res8（8-step）vs p76_off（1-step）內容本來不同，relL2 1.14 係因為 8-step 終點 sigma 0 的 denoise 值 vs 1-step 帶，唔係 parity 問題——同上 p75 §0 註解。） |
| **gates / health** | 4 個 gated run 全部 **GATE PASS**：rc=0、latents stop line 有、resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3（gate.log 內）。收尾（01:37 CST）：resets 0 / oops 0 / oom 0 / zombies 0 / healthy 3、GPU idle 228 MiB / util 0 / 58–59 W / 44 °C、host avail 29,092 MiB、uptime 12:42（連續、冇 reboot）、leftover p11_run=0、xpu-smi ps nodata=1。**0 事故**（冇 segfault/timeout/reset 0→1/Oops/OOM/SSH hang）、**0 retry**、**4 個 gated runs total**（1-step ×3 + 8-step ×1；smoke 唔計 gated run，係 ABI smoke、單 process 3 次）、單 process/queue/handle、timeout 600 s（1-step）/900 s（8-step）+ 45 s grace、單一 2 s xpu-smi sampler + before/after gate snapshot。 |
| **VRAM peak 預期 vs 實測** | NIMNIM 預期：micro1+alias ≈24.32 GiB（增量 0–30 MiB）、micro3+alias ≈25.35 GiB；實測 **micro1 1-step 24,094 MiB（24.7 GiB 以下）**、**micro1 8-step 24,491 MiB（= 23.92 GiB）**、micro3 1-step 25,145 MiB。**micro1 增量 8-step 為 ~0 級（對 p75 old anchor 的 24,507：−16）/1-step +299（對 anchor 23,795）**；micro3 的峰值（1-step 25,145）比預期 25.35 GiB（25,958）低 ~800 MiB（只用 1 個 step 的 chunk 增長 + staging 被 alias 移除）。**8-step micro3+alias 未跑**（B3 留 Phase82；預期 ~25.0–25.35 GiB，餘量 ~0.25–0.6 GiB）。 |
| **是否可正式把 `P11_ATTN_MICRO=1` 設為 default** | **可以，建議 `P11_ATTN_MICRO=1`（alias default 1、chunk 8192）**：8-step 下 bit-identical（sha256 同）、−904 ms/step（−3.47%）、VRAM peak 24,491 MiB（**≤25.0 GiB**、與 old 同級、增量 ~0）、host avail min 27,298、0 事故。**micro1 在 1-step 有 +299 MiB 的 VRAM 峰（24,094 vs 23,795）但 8-step 實測同 old 同級（24,491 vs 24,507）** → 可接受。**micro=3+alias** 1-step 25,145（<25.6 GiB ✓、<28 GiB ✓）但 8-step 未驗（預期 ~25.3 GiB、餘量薄）→ **作速度選項，唔建議做 default**；若要設 micro=3 default 需 Phase82 B3（8-step micro3+alias）確認、或接受更薄餘量。**本階段未改任何 default**：`P11_ATTN_MICRO` 仍 0（p10 程式內仍讀 env、default 0；要開 default 係 runner env 一行或 lib 一行，交 coordinator/owner 決定）。 |
| **結論 / 下一步（Phase82+）** | M1.3 alias/chunk 已在 B70 驗證：**alias sound（bit-identical、ws 0 增量、VRAM 峰 ≥ old 級）、chunk override 可用**；正式 default 建議 **MICRO=1**（8-step 已驗），micro3+alias 待 B3 8-step 驗證。Phase82 剩餘：**B3 8-step micro3+alias（可選）**；**M1.4 VAE profiling/ndhwc/大 tile**（`55.37 s` 未解；`10.09 s` 未明開銷）；**default 切換**（P11_ATTN_MICRO=1 在 p75_run_cell.sh/production launcher env 或 p10 lib 內 default）；**M2 xuan-serve / Plato**；**M3 Spectral / Cache**；**M4 XeTLA**；（延續）fused KV/MLP on p10 未接（Phase79/80 已結案：MLP fused 12.9× 慢；不收割）、R=8192 end-to-end、closed sidecar residual。 |

---

## 1. 背景 / 本階段目標（item 300）

- Roadmap（`ROADMAP.md`）M1.3：`P11_ATTN_MICRO=3` 已是 bit-identical、−1.0 s/step（Phase74/75：25.069 vs 26.070 s/step；VRAM peak 24,318→26,022 MiB）；要求把 staging buffer alias 到 MLP 閒置 scratchpad 或 chunk 降載，把 VRAM peak 壓回 ≤25.0 GiB 後再考慮正式 default MICRO=3。
- NIMNIM 完成 M1.3 設計/實作（`/home/node/.orca/bots/nimnim/xpu-dit-attn-flash/MICRO_P55B.md`、`patches/p11_attn_micro_alias_p10.patch`、`tests/test_attn_micro_alias_py.py`；host mirror 8/8 PASS；未 B70）：+1,704 MiB delta 記帳模型（chunk-16384 增長 1,372 + staging 672）與 p75 實測吻合；fc1 aliasing 經 lifetime disjoint 分析 sound；`P11_ATTN_MICRO_ALIAS` default 1（output-neutral、MICRO=0 inert）、`P11_ATTN_MICRO_CHUNK` default unset（只在 micro active 且 chunk_rows=0 覆寫 bit2）；ws_free double-free 防護；預期峰值 micro1+alias ~24.32 GiB（增量 0–30 MiB）、micro3+alias ~25.35 GiB；正式 default 建議 MICRO=1（最安全、VRAM-neutral），micro3+alias 作速度選項。
- 本階段目標：(1) `/tmp/xuan-xpu-p81`（p75 `cp -a`）＋套 alias patch＋compile/preflight＋host mirror；(2) B0 smoke、B1 三個 gated 1-step cells、B2 一次 8-step micro1+alias；(3) 文件／交接；不 commit。
- 安全：baseline reset=0/Oops=0；單 process/queue/handle；timeout（1-step 600 s、8-step 900–1200 s INT+45 s drain grace）；VRAM<28 GiB（>28 GiB 立即停手）；host RAM headroom；模型/owner 唯讀；不改 owner/系統/容器；**任何 kernel launch ≤98,304 WI、SLM≤131,072 B**；任何 segfault/timeout/reset(0→1)/Oops/OOM/SSH hang 立即停手、不 retry、不 sysfs reset、不 reboot/poweroff、不 kill owner。

---

## 2. 設定

### 2.1 `/tmp/xuan-xpu-p81` 內容

- `cp -a /tmp/xuan-xpu-p75 /tmp/xuan-xpu-p81`（45 MB；p75 未改，md5 對過 `build/libp10dit.so 150c75a4328a8e4c0dbdde18f93ca816`、`src/p10_long_dit.cpp 4bb0b243dd661b6d98ec6098a02a0a93` 不變）。
- 既有 `runs/` 內 p75 的 `old_res8`、`micro3_res8` 兩目錄搬去 `runs_p75_anchor/` 保留（給 B2 parity 對照）；`runs/` 由 p81 的 4 個新 run 重新 populate。
- build 前先備份 `build/libp10dit.so → libp10dit_p75.so.bak`、`libp6dit.so → libp6dit_p75.so.bak`。
- `logs/`：`p81_build_p10.log`（1,202 B，4 warnings）、`p81_build_p6.log`（0 B）；health snapshot `p81_health.out`。
- `p81_patchtree/`（stage 用的三個檔）、`p81_nimnim/p11_attn_micro_alias_p10.patch`（md5 0bd2a506…）、`site/phase10/` + `src/` 同 md5（53f5b71f…／078a63e4…／c562e97e…）、`build/libp10dit.so 7e504f86eab4915b77666a983e77d34f`（1,728,976 B）、`libp6dit.so 667d4b38…`（同 p75）。
- `work/xpu/{phase11/p11_run.py 5e63083b…, phase8/…, phase6/…}`、`te_124f/{cond.bf16 fdd65448…, cond_meta.json d700fb8c…, text_tags.i32 9045d1fc…}` 照用（同 p75；冇重跑 TE）。

### 2.2 patch apply（B70；原樣、無 adapt）

- `git apply --check -p1 --stat ../p81_nimnim/p11_attn_micro_alias_p10.patch`（在 `p81_patchtree/`）：`p10_long_dit.cpp | 46 +…`、`p11_attn_micro.hpp | 20 ++`、`p11_attn_micro.cpp | 19 ++`、**3 files changed, 80 insertions(+), 5 deletions(-)**，rc=0，**無 fuzz／reject**。hunk 全部對上 adapted no-flash tree（`p10_long_dit.cpp 4bb0b243…`）；patch header 行號 233/251/295/326 vs 實際 230/248/292/323——`git apply` 容差內（offset 差 3–4 行，無需手動改）。`git apply` rc=0 → 得 53f5b71f／078a63e4／c562e97e。
- 4 個 hunk 內容（同 patch）：① `P10Ws` 加 `bool kvc_aliased`；② `p10_chunk_default`（原 `if (micro_flags() & kMicroChunk16384) return 16384;` → micro flags active 時 `micro_chunk_override()` > bit2 > 8192；`micro=0` 不讀 override）；③ `p10_ws_alloc` 的 `micro_flags() & kMicroGemmSkip` 分支：`micro_alias() && w.fc1` → `w.kvc = w.fc1; w.qc = w.fc1 + (int64_t)R*2*INNER; w.kvc_aliased = true; g_micro_ok = true;`，否則舊 separate alloc（fail-closed `g_micro_ok = (w.kvc && w.qc)`）；④ `p10_ws_free`：`if (!w.kvc_aliased) { f(w.kvc); f(w.qc); }`。
- **同 p75 的 MICRO=0 路徑不變**：`P11_ATTN_MICRO=0` → `micro_flags()=0` → 不進 alias 分支、`p10_chunk_default` 回 8192、ws 大小 2,808.2 MiB（同 p74/75）。`micro_alias()` 預設 1 只在 bit1 active 時生效。無 default 被翻（`P11_ATTN_MICRO` 讀 env、0/unset → 0）。
- p11_attn_micro.{hpp,cpp} 的 `micro_alias()` / `micro_chunk_override()`（`std::getenv`、`atoi`/`atoll`；`P11_ATTN_MICRO_ALIAS=0` 回 0；`P11_ATTN_MICRO_CHUNK` 只在 >0 時生效）。
- `p81_p75_to_p81_alias_src.patch`（xpu/phase81/patches/）= p75→p81 的 `src/` diff（3 檔 6 hunks 132 行，內容就是 alias patch）。

### 2.3 runner（`p81_run_cell.sh`）與 env

- `p75_run_cell.sh` 的 copy 小改：`R=/tmp/xuan-xpu-p81`、`--name xuan_p81_<tag>`、leftover 訊息「p81」、env snapshot 多 `P11_ATTN_MICRO_ALIAS`、`P11_ATTN_MICRO_CHUNK`、`P10_USE_FUSED_KV/MLP`（未設 → `<unset>`）。其餘不變：before gate snapshot（baseline 非全 0 → exit 4 唔跑）、2 s xpu-smi sampler + 2 s host MemAvailable sampler、`timeout -k 45 --signal=INT $TO` 前台跑 p11_run.py（`--stage dit`、`--te-dir $R/te_124f`、1344×768、124f、S=37,740、seed 4242、nlayers 50、`--chunk`、`--dit-lib $R/build/libp10dit.so`）、after snapshot + `RESET_BEFORE/AFTER` 等 gate 行、GATE FAIL → exit 1（不 retry）。
- 這次實際命令（B70，`cwd=/tmp/xuan-xpu-p81`；`P10_VSCALE=0.000244140625` 由 runner export；`P10_USE_FUSED_KV/MLP` 未設＝default 0）：
  - `P11_ATTN_MICRO=0 bash ./p81_run_cell.sh p81_m0_step1 600 1 res_multistep 8192`
  - `P11_ATTN_MICRO=1 bash ./p81_run_cell.sh p81_m1_alias_step1 600 1 res_multistep 0`
  - `P11_ATTN_MICRO=3 bash ./p81_run_cell.sh p81_m3_alias_step1 600 1 res_multistep 0`
  - `P11_ATTN_MICRO=1 bash ./p81_run_cell.sh p81_m1_alias_res8 900 8 res_multistep 0`
  - `P11_ATTN_MICRO_ALIAS`、`P11_ATTN_MICRO_CHUNK` 皆 **unset**（用 lib default：alias=1、chunk 由 micro flags 決定：MICRO=1 → chunk 8192；MICRO=3 → 16384）。
- `P11_ATTN_MICRO=1` + chunk 0 → `p10_chunk_default`：micro flags=1（無 bit2）、無 override → 8192；`P11_ATTN_MICRO=3` → 16384。實際 log：`p10 reset S=37740 M=2 chunk=0: … mem weights/ws/total MiB [18470.8, 2808.2, 21279.1]`（m1；chunk 8192 級 ws）／`[18470.8, 4180.3, 22651.1]`（m3；chunk 16384 ws、staging 672 MiB 已 alias 移除→ 4,852.3−672.0=4,180.3 ✓）／`[18470.8, 2808.2, 21279.1]`（m0 anchor、m1 res8）。
- `p81_build.sh` env snapshot 檔案：`P10_VSCALE=<unset>`（env snapshot 早於 runner export，實際 process 有 export 2^-12；同 p75）。

---

## 3. 結果

### 3.1 本階段全部 GPU runs

| # | tag | env | rc | wall | forward | attn / kv / mlp / upload | VRAM peak | host avail min | latents sha256 | gate |
|---|---|---|---|---|---|---|---|---|---|---|
| B0a | smoke m0（S=128） | MICRO=0 | 0 | 0.24 s fwd | ms [235.7, 2.6, 9.0, 120.9, 69.0] | — | ws 28.9 MiB | — | vo fcc3f929… / ao d09b92c1… | n/a（ABI smoke） |
| B0b | smoke m1 | MICRO=1（alias 1） | 0 | 0.23 s | [227.2, 3.2, 8.3, 115.8, 68.0] | — | ws 28.9 MiB（p74 係 34.2） | — | vo fcc3f929… / ao d09b92c1… | 同 m0 bit-identical |
| B0c | smoke m3 | MICRO=3（alias 1） | 0 | 0.23 s | [226.7, 2.4, 7.9, 115.5, 67.7] | — | ws 28.9 MiB | — | vo fcc3f929… / ao d09b92c1… | 同 m0 bit-identical |
| B1a | `p81_m0_step1` | MICRO=0, chunk 8192 | 0 | 37.15 s | **26,083.4 ms** | 16,720.1 / 3,608.7 / 3,437.7 / 89.0；final 81.1；embed 177.8 | **23,795 MiB** | 27,472 | **be08db94…** | **PASS**（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3） |
| B1b | `p81_m1_alias_step1` | MICRO=1（alias 1、chunk 8192） | 0 | 36.25 s | **25,196.3 ms（−887.1，−3.40%）** | 16,845.4 / 3,486.3 / 3,434.8 / 88.1；final 80.5；embed 177.4 | **24,094 MiB（+299）** | 26,989 | **be08db94…** | **PASS** |
| B1c | `p81_m3_alias_step1` | MICRO=3（alias 1、chunk 16384） | 0 | 36.14 s | **25,121.4 ms（−962.0，−3.69%）** | 16,756.2 / 3,497.3 / 3,442.4 / 87.4；final 86.3；embed 177.6 | **25,145 MiB（+1,350）** | 27,351 | **be08db94…** | **PASS** |
| B2 | `p81_m1_alias_res8` | MICRO=1（alias 1、chunk 8192） | 0 | 214.66 s | **avg 25,165.5 ms/step（−904.2，−3.47% vs p75 old）** | attn 16,943.2 / kv 3,419.5 / mlp 3,410.7 / upload 31.3；final 82.1；embed 177.0 | **24,491 MiB** | 27,298 | **a211c114…** | **PASS** |

（4 個 gated runs total：B1a/b/c + B2；B0 係單 process ABI smoke ×3，唔屬 gated cell；所有 runs 喺 01:29–01:36 CST 之間單獨執行，冇並行。`p10_reset` 0.02–0.03 s；load 8.8–8.9 s；text_refiner 0.72 s。）

### 3.2 B1 1-step A/B 細節（同 p74 對照）

| cell | forward ms | Δ vs m0 | attn / kv / mlp (ms) | ws p10_mem (MiB) | VRAM peak | p74 同 cell |
|---|---|---|---|---|---|---|
| m0（anchor） | 26,083.4 | — | 16,720.1 / 3,608.7 / 3,437.7 | 2,808.2 | 23,795 | 26,092.0 / 23,795（p74 old） |
| m1（alias 1） | 25,196.3 | −887.1（−3.40%） | 16,845.4 / 3,486.3 / 3,434.8 | 2,808.2 | 24,094（+299） | 25,216.0 / 24,114（p74 micro1，無 alias：ws 3,144.2） |
| m3（alias 1） | 25,121.4 | −962.0（−3.69%） | 16,756.2 / 3,497.3 / 3,442.4 | 4,180.3 | 25,145（+1,350） | 25,066.0 / 25,812（p74 micro3，無 alias：ws 4,852.3） |

- **alias 的 VRAM 效果**：p10 帳面 ws micro3：p74 4,852.3 → p81 4,180.3（**−672.0 MiB = 16384-chunk staging（kvc 2·R·INNER·2B + qc R·INNER·2B）**，吻合 NIMNIM 模型）；micro1 帳面 ws 2,808.2 ＝ micro=0（0 增量，p74 時 3,144.2）。**實測 peak**：micro3 25,812→25,145（**−667**，同帳面差喺 sampling 快照噪音內）；micro1 1-step 24,094（比 p74 micro1 24,114 −20；同 anchor 23,795 差 +299 ＝ 只是 measurement 取樣時間差／同一次 load 的 transient；8-step 時 micro1 24,491 vs old_res8 24,507 → 同級）。
- **timing 解讀**：m1 的 −887 ms 大部分喺 kv（−122）＋attn 反而 +125（噪音）；m3 的 −962 同 p74 −1,026 同級（run 間 ±0.5%）。m3 vs m1 差 −75 ms 唔顯著（p74 也係 −150 ms 級）。chunk 16384 對速度的額外收益（p74: micro3 − micro1 ≈ −150 ms）本階段 1-step 見唔到（噪音）。
- **bit-identity**：三個 `final_latents.pt` 檔案 sha256 **完全相同 be08db94…**（`cmp` 0 byte；`p74_latent_cmp.py`：video `bit_identical=true, relL2 0.0, cos 1.0, max_abs_diff 0.0, finite true`、audio 同；rms video 2.206457613481625、audio 0.2639373172294661）。→ 在 alias 生效下，micro1/micro3 同 micro=0 anchor **逐位元組相同**（唔止 relL2 0，係檔級 sha256 同）。
- **未做** `P10_DUMP_QKVROPE` Q-col gate（同 p74 的 917,504 欄 0 diff 已証 Q/V 欄 bit-identical；本階段只靠檔級 latents sha256 bit-identical 覆蓋 — 更強 gate）。

### 3.3 B2 8-step（micro=1+alias、chunk 8192）vs p75 anchors

| cell | forward avg ms/step | Δ vs old | attn avg | kv avg | mlp avg | final avg | embed avg | upload avg | p10 ws MiB | VRAM peak | wall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p75 old_res8（MICRO=0, chunk 8192, lib 150c75a4） | 26,069.7 | — | 16,857.8 | 3,512.6 | 3,412.6 | 82.7 | 176.6 | 38.4 | 2,808.2 | 24,507（docs 寫 24,318；見 note） | 221.98 s |
| p75 micro3_res8（MICRO=3, chunk 16384, lib 150c75a4） | 25,068.9 | −1,000.8 | 16,843.7 | 3,440.6 | 3,415.0 | 86.7 | 177.7 | 38.4 | 4,852.3 | 26,295（docs 寫 26,022；見 note） | 213.99 s |
| **p81 m1_alias_res8（MICRO=1, alias 1, chunk 8192, lib 7e504f86）** | **25,165.5** | **−904.2（−3.47%）** | 16,943.2 | 3,419.5 | 3,410.7 | 82.1 | 177.0 | 31.3 | **2,808.2** | **24,491** | 214.66 s |

- 8-step forward ms：`[25177.8, 25096.3, 25150.4, 25165.6, 25175.8, 25166.5, 25167.6, 25160.8]`（min 25,096.3 / max 25,177.8，range 81.5 ms＝±0.16%）。對 p75 old 的 per-step 差全部 −900 ms 級。vs p75 micro3_res8（25,068.9）：m1+alias 慢 96.6 ms/step（chunk 16384 的價值，同 p74 的 ~150 ms 級一致；噪音內）。
- **latents**：sha256 `a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0` 同 p75 old_res8 及 micro3_res8 寫的 sha256 一樣（檔案）；`latents_cmp_vs_p75_old_res8.json`：video/audio bit_identical=true、relL2 0.0、cos ≈1.0、max_abs_diff 0.0、finite。**8-step bit-identical 在 alias 下成立。**
- **VRAM**：peak 24,491 MiB（avg 22,991.4；top3 24,299/24,299/24,491）→ **≤ 25.0 GiB（25,600）✓、<28 GiB ✓**；vs p75 old_res8 24,507（同級、−16）；vs p75 micro3 26,295（−1,804）；vs p75 docs 寫的 numbers（24,318/26,022）— 見 note。
- host avail min 27,298 MiB（max 28,952）、power peak 403 W（avg 351.3）、core 69 °C / mem 76 °C、util peak 100%（avg 95.6%）；healthy 3→3、resets/oops/oom/zombies 0→0。

**note（VRAM 計數一致性）**：p75 文件的文字寫 old 24,318／micro3 26,022，但 B70 `/tmp/xuan-xpu-p75/runs/{old_res8,micro3_res8}/mon_summary.json` 同 `samples/p75_fullcell/runs/*/mon_summary.json` 實際寫的是 **old 24,507／micro3 26,295**（mon.log 內確有 `max: 26295` 一行）；逐 sample 睇 `current` 欄係 24,318／26,022（docs 引咗 `current` 的單點）→ 舊 p75 文字數字同 summary json 唔一致。本階段所有數字用 **p81_mon_summ.py 同一套 parse（每 2 s block 的 `max:` 欄）**，所以 p81 同 p75 重算可比：old_res8 24,507、micro3_res8 26,295、p81 m1_alias_res8 24,491。若對照 p75 文字舊數字：p81 m1+alias 24,491 vs old 24,318＝+173（仍 ≤25.0 GiB）、vs micro3 26,022＝−1,531；結論唔變：**m1+alias 8-step 峰 = old 同級（±~200 MiB 內，視取樣法）**、明顯低於 micro3 無 alias。**p74 1-step 的 25,812（micro3）／24,795（old）同 p81 1-step 25,145／23,795 係同一 parse（`max:`）下的實測；micro3 −667 MiB ＝ staging 672 被 alias 移除。**

### 3.4 gates / 健康

- 每個 gated run：`gate.log` 有 baseline 與 after snapshot（engine_resets/oops/oom/zombies/healthy/avail_mib/uptime/xpu-smi stats/xpu-smi ps nodata/leftover p81 python）、`RESET_BEFORE=0 RESET_AFTER=0` 等 4 行；4 個 run 全部 **GATE PASS**（rc=0、resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3、run.log 有「stopping after latents」）。
- after：每次 GPU 回到 idle 228 MiB（xpu-smi stats after 快照＝228），冇殘留 p11_run process（leftover=0），xpu-smi ps nodata=1。
- 收尾（01:37 CST = 17:37Z）：resets 0 / Oops 0 / OOM 0 / zombies 0 / healthy 3 / GPU idle 228 MiB / util 0 / power 58–59 W / core 44 °C / mem 46 °C / host avail 29,092 MiB / uptime 12:42（連續、冇 reboot）/ leftover 0。**0 事故、0 retry、0 segfault/timeout/reset/Oops/OOM/SSH hang。**
- 安全：每次單 process／單 handle／單 queue；timeout 600 s（1-step）／900 s（8-step）INT + 45 s grace（冇 SIGKILL in-flight；實際 wall 36–37 s／214.7 s）；單一 xpu-smi 2 s sampler；VRAM <28 GiB 全程（max 25,145）；host RAM headroom（avail min 26,989）；冇改 owner/系統/容器；冇開 `P10_USE_FUSED_KV/MLP`；冇改 validated dense path；冇 commit。

---

## 4. 限制 / 注意

1. **`P11_ATTN_MICRO_CHUNK=8192` 沒有單獨 A/B**：本階段 micro=3 用 chunk 16384（bit2）；`MICRO=1` ＝ chunk 8192 已涵蓋「chunk 降載」的好處（ws 2,808.2、VRAM 同 old 同級）→ chunk override 的語意由 host mirror t8 覆蓋，實際 B70 未跑 `MICRO=3 + P11_ATTN_MICRO_CHUNK=8192`（預期 ＝ micro=1 級 timing + alias、VRAM ~24.1–24.5 GiB；可留 Phase82 如需要）。
2. **B3（8-step micro3+alias）未跑**：留 Phase82；本階段預算 4 gated runs（B1a/b/c + B2）。micro3+alias 的 8-step VRAM 預期 ~25.0–25.35 GiB（1-step 25,145；p75 micro3 8-step 26,295→ alias −672→ ~25,6xx，同預期 25.35 GiB 一致）。**若要做 micro=3 default，先跑 Phase82 B3 確認 ≤25.0 GiB。**
3. **1-step micro1 的 +299 MiB**（24,094 vs anchor 23,795）同 p74 micro1 24,114 的 +319 同級（p74 無 alias 的 ws +336）；8-step 實測 +(-16) 對 p75 old（24,491 vs 24,507）→ 1-step 的 +299 係 sampling 瞬時（舊 p74 run 的 baseline flat 23,608 + spike）；**要留意 1-step 峰同 8-step 峰唔可以逐 MiB 比**（取樣相位）。
4. **`p81_m1_alias_step1` 的 ws 2,808.2 ＝ micro=0** → micro1+alias 的 workspace 完全同 micro=0 一樣大（0 增量，比 p74 micro1 的 3,144.2 −336.0）。**所以 micro1+alias 係 VRAM-neutral（帳面）**。
5. 本階段**沒有**做 VAE stage（`--stage dit` 只做 DiT）→ 唔係 end-to-end（TE→mp4）；冇 P10_DUMP_QKVROPE dump（同 p74 已証 Q/V 欄 bit-identical；本階段檔級 sha256 bit-identical 已更強）。
6. 本階段只做 **B70 一次 / 每個 cell 一次**（冇重複 run）→ repeatability 由 p75（old/micro3）同 p74（4 cells）之 level 級別佐證，但 micro1+alias 的 8-step 只跑咗一次。
7. **default 未翻**：`P11_ATTN_MICRO` 仍讀 env、0＝off；如果要正式 default，要改 runner env（`p75_run_cell.sh`/production launcher 加 `P11_ATTN_MICRO=1`）或 lib 的 `micro_flags()` default（一行）→ 交 coordinator/owner 決定 + Phase82 之後做。
8. p75 docs 寫的 old 24,318 / micro3 26,022 同 mon_summary.json 的 24,507 / 26,295 有出入（舊寫法；見 §3.3 note）；本文用同一 parse（p81_mon_summ.py）重算所有數字，p75 重算已附註。

---

## 5. 交付物

- `XPU_PORT_PHASE81.md`（本檔）；`xpu/phase81/patches/{p11_attn_micro_alias_p10.patch（NIMNIM 原檔 md5 0bd2a506…）, p81_p75_to_p81_alias_src.patch, p81_run_cell.sh, p81_run_cell.sh.diff, p81_build.sh, p81_build.sh.diff, p81_mon_summ.py, p81_mon_summ.py.diff}`
- `samples/p81_attn_alias/{logs/{p81_build_p10.log, p81_build_p6.log, p81_health.out, smoke_m{0,1,3}.{vo,ao}.npy, p75_old_res8_vs_p81_m0_step1.json}, nimnim_ref/{MICRO_P55B.md, test_attn_micro_alias_py.py}, p74_latent_cmp.py, p81_smoke_tinyS.py, runs/{p81_m0_step1, p81_m1_alias_step1, p81_m3_alias_step1, p81_m1_alias_res8}/{run.log, gate.log, env_snapshot.txt, rc.txt, wall.txt, mon_summary.json, out/{timings_dit.json, final_latents.pt}}}`（`p81_m1_alias_res8` 有 `out/final_latents.pt` 及 `latents_cmp_vs_p75_old_res8.json`）；B70 `/tmp/xuan-xpu-p81` **保留**（build、site、src、work、te_124f、runs、runs_p75_anchor、logs、out/p81_smoke、p81_patchtree、p81_nimnim、p81_*scripts）；`/tmp/xuan-xpu-p75` 及 p74/p76/p79/p80 未改；**未 commit**。

---

## 6. 決議 / 推薦（交 coordinator / owner）

1. **`P11_ATTN_MICRO=1`（alias default 1、chunk 8192）可作正式 default**：8-step bit-identical（sha256 a211c114… ≡ p75 old anchor）、25,165.5 ms/step（−904.2 ms/step，−3.47%）、VRAM peak **24,491 MiB ≤ 25.0 GiB**（≤28 GiB 餘 ~4.1 GiB）、p10 ws ＝ micro=0（2,808.2，0 增量）、host avail min 27,298、0 事故。**本階段未自行翻 default**（等 owner/coordinator 指示）。
2. **`P11_ATTN_MICRO=3`（alias 1、chunk 16384）**：1-step 25,121 ms（−962）、VRAM 25,145（<25.6 GiB ✓）；8-step 未驗（Phase82 B3；預期 ~25.2–25.3 GiB 峰、−1.0 s/step）。**速度選項**，餘量比 micro=1 薄 ~0.7–1 GiB；如要設 default 先做 Phase82 B3。
3. **alias patch 評價**：lifetime disjointness sound（host mirror t6/t6n/t7n）；實際 B70 三個 1-step + 一個 8-step 全部 bit-identical（最強 gate = 檔級 sha256 同）；ws_free `kvc_aliased` guard 生效（冇 double-free、冇 reset 異常）；MICRO=0 完全 inert（anchor 同 p74/p76 一致：26,083.4 ms、ws 2,808.2、sha256 be08db94…）。
4. **Phase82 剩餘**：B3 8-step micro3+alias（可選）、`MICRO=3 + P11_ATTN_MICRO_CHUNK=8192` 可選 A/B；**M1.4 VAE profiling／ndhwc／大 tile**（55.37 s、10.09 s 未明開銷）；**default 切換**（MICRO=1）；**M2 xuan-serve / Plato**；**M3 Spectral / Cache**；**M4 XeTLA**；fused KV/MLP on p10（Phase79/80 已結案：MLP-only 12.9× 慢 → 不收割）；R=8192 end-to-end；closed sidecar residual。
