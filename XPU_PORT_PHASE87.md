# XPU 第八十七階段：Roadmap M1.4 — B70 套用 NIMNIM streaming chunked mux patch 並做一次 gated 驗證（item 370）

日期：2026-12-26（CST 04:26–04:52；UTC 20:26–20:52）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p87`（由 `/tmp/xuan-xpu-p85` 派生；**保留**）；`/tmp/xuan-xpu-p85`、`p86`、`p84`、`p83`、`p82`、`p81`、`p75`… 保留未改 · bot-2／NIMNIM 原檔唯讀 · 未改 owner venv／`~/h3-intel`（vendor 唯讀）／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit · **冇傳私密資料**。
環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1、oneDNN 2026.1.1、owner venv torch 2.15.0+xpu、xpu-smi 2.2.0、uptime 15:32→15:53（連續、冇 reboot）。**pre-run baseline（20:33:51 UTC）：resets=0 / Oops=0 / OOM=0 / zombies=0 / healthy=3 / GPU idle 228 MiB / 58 W / temp 41/42 °C / host avail 29,095 MiB / xpu-smi ps nodata=1 / leftover p11_run=0。**

> **本階段一句話**：由 `/tmp/xuan-xpu-p85` copy 得 `/tmp/xuan-xpu-p87`（p85 tree 原樣未改），NIMNIM 的 **vendor `on_chunk_finalize` hook**（6 個 literal context 全中；patched vae.py md5 46834758… → **b30098d1…**）＋ **runner streaming mux**（patched p11_run.py 3b70db94… → **07ac259e…**，含 1 行 `P87_VENDOR` override 適應）都 clean apply；靜態檢查（py_compile/AST/owner-venv import/`GUARD: PASS`）全過；**一次 gated streaming-mux run**（`p87_stream_mux_124f`，`P11_VAE_STREAM_MUX=1 P11_VAE_TIMERS=1 P11_VAE_ASYNC_IO=1 P11_VAE_AUDIO_THREAD=1`、`P87_VENDOR=$R/vendor_snapshot/ComfyUI`）：**rc=0、GATE PASS**、**wall 610.054 s**、**decode 55.436 s（不變）**、mux 1.621、total 606.305；**streaming 喺 pre-decode 啟用（log：`stream mux: enabled (frames=124, 1344x768, …)`）但 consumer 收唔到任何 chunk → `_parts_q.get(timeout=600)` → `Empty` → fail-closed legacy 重 mux（`stream_mux_fell_back: true`）**；**輸出 mp4 3a4c13da…／wav d5bb3569…／frames 75ce3e6a…／5 previews 全部同 anchors byte-identical**（fallback 路徑正確）；resets/Oops/OOM/zombies **0→0**、healthy 3→3、VRAM peak 6,329 MiB、host avail min 24,682 MiB、power 253 W、core 56 °C／mem 64 °C、**0 事故、0 retry**。**根因（P87.1，NIMNIM runner patch 缺陷）**：`_on_chunk = None`（line 220）之後從未綁定 `_on_chunk = _on_chunk_finalize`；`_decode_with_cb` 傳 `on_chunk_finalize=None` → vendor hook 永不進入 → `_parts_q` 空 → consumer 600 s timeout → fallback；**一行修正**已入 `xpu/phase87/patches/p87_p11_stream_mux_patcher.py`（md5 ed517639…，scratch re-apply md5 a9289b8c…），**本階段不再跑 GPU**（一次 run 規則、無 retry）；**streaming 未經 B70 成功驗證 → 不可 default、不建議視為已落地**。Phase 88 建議：套用 P87.1 一行修正 + 再一次 gated streaming run（或直接收手，見 §6）。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 370，Roadmap M1.4）** | (1) 準備 `/tmp/xuan-xpu-p87`（p85 copy）＋讀 NIMNIM NOTES/VERIFICATION/diff/patchers＋確認 tree md5/vendor 位置＋apply 兩個 patch（vendor hook＋runner streaming mux；default OFF；記錄 drift/adapt；唔用 weight-copy cache、唔動 owner venv）；(2) **一次** gated streaming-mux run（安全 envelope 同 Phase 83–86；timeout 900 s INT＋45 s grace；單 process/queue/handle；VRAM<28 GiB；監控/gate；無 retry）；(3) `XPU_PORT_PHASE87.md`＋`xpu/phase87/patches/`＋`samples/p87_stream_mux/`；唔 commit、唔傳私密資料。 |
| **p87 tree（B70 `/tmp/xuan-xpu-p87`，保留）** | `tar` copy `/tmp/xuan-xpu-p85`（排除 `runs/`、`runs_p75_anchor/`、`__pycache__`）。`work/xpu/phase11/p11_run.py.p87.orig` md5 **3b70db9420bedbac4c39e2bf6071e28a**（= p85 tree runner = p86 `.p86.orig`；原 p85 tree 未改 md5 同值）；`p11_run.py.p85.orig` md5 5e63083b…（worktree validated origin）；**`p11_run.py` md5 07ac259e50e7f8f739468d8f73232c74**（NIMNIM 6 edits + P87_VENDOR 1 行）。`vendor_snapshot/ComfyUI/`（由 p86 snapshot `cp -a`，815 MB；`vae.py.p87.orig` md5 **46834758bfc58a95c89706249fbc77ca** = owner 原值，owner 原檔未改；patched `vae.py` md5 **b30098d1b6886cc6f4f1fd6f7d34a04f**；`sd.py` fb5879f9…、`ops.py` 096aeace… = owner 原值）。`runs/p82_default_res8/out/final_latents.pt` sha256 **a211c114…**（從 p85 拷入）。`p87_run_vae.sh` md5 74a78665…、`p87_guard.sh` md5 5831460d…、`p87_consumer_unit.py` md5 f33377d8…、`p87_p11_run_py.diff` md5 6dfa2756…（365 行，256 個 `+`）、`p87_vendor_vae_py.diff` md5 5348995c…（53 行）。`/tmp/xuan-p87-nimnim/`（NIMNIM p87 artifact 唯讀 copy；patchers md5 1d32d23a… / 0f5f531a…）。`p86_run_vae.sh.ref`、`p86_run.log.ref`（參考）。**冇 build**（`build/libp10dit.so` md5 7451dda5… 不變、`--stage vae` 唔 load 佢）；**冇 p86 profiling hooks**（p85 派生；`grep -c P86_VAE_DECODE_PROF\|p86_prof p11_run.py` = 0）；**冇 weight-copy cache**（`P87-WEIGHT-CACHE-DESIGN.md` 只設計、default off、未用；owner venv 未改）。 |
| **Patch apply（NIMNIM literal patcher，clean）** | ① **vendor**：`p87_vendor_on_chunk_patcher.py …/vae.py --check` → 6 context 全中（`1-sig-temporal`、`2-writepart-hook`、`3-sig-decode`〔2 occurrences, first replaced〕、`4-noncausal-guard`、`5-still-guard`、`6-forward`）→ apply OK；`--check` 有 WARN：snapshot md5 46834758… ≠ patcher 生成時的 public-master md5（expected drift；per-context 係真正 gate、全部 pass）。② **runner**：`p87_p11_stream_mux_patcher.py --check` → 6 個 edit（`0-imports`、`1-toggle`、`2-setup`、`3-fr-branch`、`4-artifacts`、`5-mux`）全部 context OK、各恰好一次 → apply OK。**唯一 adapt（記錄）**：p85 runner 冇 vendor override（p86 有 `P86_VENDOR`）→ 加 1 行 `VENDOR = os.environ.get("P87_VENDOR") or "/home/imbelliz/h3-intel/vendor/ComfyUI"`（p86 diff 同款 pattern）；此外無其他 context 差異、無 fuzz、無手動 edit。 |
| **靜態檢查（CPU／preflight）** | `py_compile` OK（owner venv，p11_run.py＋patched vae.py）、`ast.parse` OK；`GUARD: PASS`（`p87_guard.sh`：md5 identity ×5〔base、p85 tree untouched、patched runner、vendor orig、owner vendor untouched、vendor patched〕；toggle literal 1 次；owner venv import patched snapshot `comfy.ldm.minimax.vae`（md5 b30098d1…）；`decode_temporal` params `['self','z','output_buffer','on_chunk_finalize']`、`decode` 同；default `None` True/True；`torch.xpu.Event()` constructible；`intermediate_device()==cpu`）。**fail-closed trip test（CPU）**：`p87_consumer_unit.py` → per-chunk uint8 轉換 == whole-tensor 轉換 **True**（語義正確）；synthetic 96×64 stream vs legacy container bytes **不同**（極細 frame 的 x264 framing；檔內註明；真正 1344×768 由 gated run 驗）；decoded frames 不同（同因）；`torch.xpu.Event` constructible True；rc=0。**另**：`torch.xpu.Event()` 由非 XPU thread construct/record/sync 成功（construct ~µs、record 58 ms〔首次 lazy init〕、sync 0.00001 s）。 |
| **Run 1（唯一 gated GPU run）`p87_stream_mux_124f`** | `bash ./p87_run_vae.sh p87_stream_mux_124f 900`（script exports `PYTHONUNBUFFERED=1 P87_VENDOR=$R/vendor_snapshot/ComfyUI P11_VAE_STREAM_MUX=1 P11_VAE_TIMERS=1 P11_VAE_ASYNC_IO=1 P11_VAE_AUDIO_THREAD=1`；`timeout -k 45 --signal=INT 900`；單 process／queue／handle；before/after gate；no retry）；**rc=0、GATE PASS**（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3；`RESET_BEFORE=0 RESET_AFTER=0 …`），**wall 610.0538 s**；timings_vae：video load 0.1749 / **video decode 55.4357** / **mux 1.6212** / **total 606.3051**、`stream_mux_fell_back: true`。`p84_segments`：t_load_latents 0.0094、t_comfy_import 1.7588（cumulative）、t_video_load 0.1749、t_decode 55.4357、**t_uint8_d2h 545.1255**（= consumer 等 chunk 的 600 s timeout − 55.4 s decode 附近；見 §3）、t_audio_load 0.0738、t_audio_decode 1.8001、t_av_import 0.0（streaming 路徑喺 pre-decode 已 import av；`_mark("t_av_import_s")` 唔再行）、t_mux 1.6212、t_np_save 4.8705、t_previews 1.0827。**run.log 17 行**：`stream mux: enabled (frames=124, 1344x768, chunks via on_chunk_finalize)` → `video decoded 55.4s` → traceback（`_stream_mux_job` line 299 `_parts_q.get(timeout=…)` → `_queue.Empty`）→ `stream mux FAILED -> legacy whole-file fallback: Empty()` → `loading audio VAE … audio decoded 1.8s` → `wrote …mp4 (5.43 MB) in total 606.3s` → timings JSON（`stream_mux_fell_back: true`）。**mon**：262 RAW samples、VRAM peak **6,329 MiB**（avg 6,090.3；top3 6296/6296/6329）、host avail min **24,682**／max 29,082 MiB（305 samples）、power peak **253 W**（avg 76.9）、core **56 °C**／mem **64 °C**、util peak 100 %（avg 9.5 %）；GPU 僅頭 ~58 s util=100（decode 窗），之後 util=0、power 低於 62 W 直到結尾（consumer 等待期；VRAM 一直 6,109 MiB − 6296）。**0 事故、0 retry、1 gated run total**。 |
| **輸出 parity（byte-level）** | mp4 **3a4c13dad9d8416860637d7f26287352b2ee2d1dddb29ee95303b06378f0f0e1**（5,429,415 B；= p83/p84/p85/p86 anchor；legacy fallback 重 mux）、wav **d5bb3569ade45bfb6bd202b973345b192b41266c2040005d462b4ab7cbb6f07d**（662,444 B）、frames_uint8.npy **75ce3e6abce2bb6de572dac304f06d9cc50ce9fe21c96e4198dc3376feeb3dc4**（383,975,552 B）、previews ×5（2e372494…／e6eed331…／ec59a466…／5284dc11…／a0b78a1d…）**全部 byte-identical to anchors** → **fail-closed fallback 正確**（partial file 已刪、legacy 重 mux、輸出同 anchors 一 byte 不差）；gold parity 不變。**注意：呢個係 fallback 路徑的 parity（等於 p85/p86 legacy），唔係 streaming 路徑的 parity**（streaming 未成功執行過）。 |
| **gates / health** | gate.log before（20:33:57Z：resets 0/oops 0/oom 0/zombies 0/healthy 3/avail 29,103/GPU util 0/58 W/41 °C core、42 °C mem/228 MiB/ps nodata=1/leftover 0）→ after（20:44:08Z：resets 0/oops 0/oom 0/zombies 0/healthy 3/avail 28,691/util 0/59 W/44 °C core、44 °C mem/228 MiB/leftover 0）→ `RESET 0→0 OOPS 0→0 OOM 0→0 ZOMBIES 0→0`；收尾（20:47:32Z：resets 0 / oops 0 / oom 0 / zombies 0 / healthy 3 / util 0 / 58 W / 42/42 °C / GPU 228 MiB idle / avail 29,078 MiB / leftover 0）。**0 事故**。 |
| **與 Phase 85／86 anchor 對照（預期 vs 實際）** | **預期**（NIMNIM VERIFICATION G4）：wall ≤ 63.9（stretch ≤63.0）、total ≈ 59.3–60.3、decode ±1 s of 55.407、mux overlapped、gap ≤1.5。**實際**：wall **610.054**（+544.7 vs p86）、total **606.305**、decode **55.436**（+0.029，OK）、mux 1.621（legacy；streaming 冇 overlap）、**gap = total − decode − vload − mux − aload − adec = 606.305 − 55.436 − 0.175 − 1.621 − 0.074 − 1.800 = 547.20 s**（= t_uint8_d2h 545.13＋comfy import 1.75＋av 0.0＋residual ≈ 0.32；即 consumer timeout 成本）。**G1 PASS**（rc 0、gate 0→0、healthy 3→3）；**G2**：`enabled` line 有、**冇** `DISABLED`，但**有** `FAILED -> legacy` line → streaming 有跑（pre-decode 全 setup 成功）但冇 overlap → **G2 不完全成立**；**G3 PASS**（decode ±1 s）；**G4 FAIL**（wall 610 vs 預期 ≤63.9）；**G5 FAIL**（streaming 路徑冇 mp4；fallback mp4 == anchor bytes → 呢個係 legacy gate，非 streaming gate）；**G6 PASS**（fallback 產物）；**G7 PASS**（格式同 anchors 一致：mp4 5,429,415 B／wav 662,444 B）；**G8 PASS**（VRAM 6,329；consumer 唔加 VRAM）；**G9 FAIL**：`timings["stream_mux_fell_back"]=true`、`stream_mux` key 喺 timings_vae.json ** absent**（patch 只在 streaming 成功分支時寫；`_seg["t_stream_mux_consumer_s"]` 以 None 寫入，未出現在 timings_vae.json dump? 見 §3 附註）；**G10 FAIL total/gap**。**→ 判定：streaming 落地失敗（P87.1），fallback 正確、輸出 parity OK、硬體健康 OK。** |
| **結論 / 下一步（Phase 88 建議）** | **streaming chunked mux 未成立（未達 wall −1.5–2.5 s 預期；wall +544.7 s、total +544.7 s 因 consumer timeout）**。**根因已定位＋一行修正**（`_on_chunk = _on_chunk_finalize`）。**Phase 88 建議**：(1)（最高優先、低風險）套用 P87.1 一行修正（patcher md5 ed517639…；scratch 已驗 md5 a9289b8c… = B70 runner + 1 行），**再一次** gated streaming run（同 envelope；預期 wall 63–64 s、decode 55.4 s、mux overlap、mp4 byte-identical）→ 成功才考慮把 STREAM_MUX default ON（需再驗 default-off byte-identical＋off/on combo 矩陣）；若再失敗 → 終止 streaming 路線，記錄「vendor-hook＋consumer thread 架構未證明可 overlap 於此 XPU 環境」；(2) **Roadmap M1.4 re-scope（現時可達 VAE stage）**：p86 實測 total 61.6 s／wall 65.4 s；若 streaming 修好預期 VAE stage ~59.3–60.3 s（wall ~63–64 s）；**現時已達 = 61.6 s（p86）、streaming 修好後 ~59.5–60.3 s 為實際 floor**（decode 55.4 s GPU-bound + comfy import 1.8＋audio 1.8＋tail ~1.5–2）；**≤48–54 s 仍未達**（需 decode device 工作 −7–13 s；無安全 lever）→ 建議 re-scope Roadmap M1.4 目標為「VAE stage ≤ 60–62 s（decode 55.4＋tail ~5–6 s）」，或另立 milestone；**(3) M2 xuan-serve/Plato、M3 Spectral/Cache、M4 XeTLA**（roadmap 下一個 milestone；依 `ROADMAP.md`）；**(4) torch.compile／eager int8 path 研究**（Phase 86 量化/rotation 1.33 s enqueue＋eager body 0.8 s enqueue；最大潛力但高風險；需 inductor XPU 驗證）；**(5) output_buffer D2H／intermediate_device 線索**（Phase 86 §5 (j)）；**(6) 可選：audio VAE decode on CPU inside audio thread during decode**（NIMNIM NOTES §1.7 建議：可 hide 1.8 s，令 tail ~0.3 s；需 parity/VRAM check）。 |

---

## 1. 背景 / 本階段目標（item 370）

- Roadmap M1.4（`ROADMAP.md` §M1.4）：Video VAE Decode（55.37 s）無損快贏，目標 VAE stage ≤48–54 s，gold parity video relL2 0.0387／cos 0.9994。Phase 86 已完成（`XPU_PORT_PHASE86.md`，item 360）：decode 55.407 s 中 CPU enqueue 只 4,175.4 ms（7.54 %），其餘 51,231.5 ms（92.46 %）係 device-async GPU-bound；attention enqueue 143.1 ms（SDPA ~4.6 %）；XPU 冇 weight dequant（eager int8 backend），weight-dequant cache 不適用；wall 65.372 s／total 61.613／mux 1.585／gap 2.569；outputs byte-identical anchors（mp4 3a4c13da／wav d5bb3569／frames 75ce3e6a／5 previews）；resets 0→0／healthy 3。**Phase 86 §6 建議 Phase 87：streaming chunked mux（第 1 優先）**。
- NIMNIM 已完成 Phase 87 streaming chunked mux 實作（`/home/node/.orca/bots/nimnim/p87-stream-mux/`：NOTES-P87-STREAM-MUX.md 含 STREAM_MUX×ASYNC_IO×AUDIO_THREAD 互動矩陣、VERIFICATION-P87.md G1–G10、2 個 diff + 2 個 literal patcher；未 apply／未 commit／未 B70）：
  * **Vendor hook**：`decode_temporal` 加 optional `on_chunk_finalize(dec, write_pos)`（default None = byte-identical；noncausal/still 分支 fail-closed raise），在每個 part 的 in-queue XPU→CPU copy 後觸發。
  * **Runner patch**（對精確 p85 base md5 3b70db94）：decode 前啟動 consumer thread，等 per-chunk `torch.xpu.Event` progress points、轉 uint8、餵同一個 single-session PyAV h264/aac mux；encode/mux 與 decode 尾段重疊，container/packet 順序不變（預期 mp4 byte-identical；frame-exact-uint8 為次要 gate）。
  * **Fail-closed**：任何失敗丟棄 partial file 並用精確 legacy-path copy 重 mux，不出壞檔。
  * **兩個 patcher 本機測試**（apply/diff reviewed drafts byte-identical、py_compile+AST OK、fail-closed trip test exit2）；drift 風險：p86-tree runner apply `.p86.orig`；B70 vendor snapshot md5 46834758 vs public master（context-asserted patcher）；CPU-output-buffer 假設由 consumer runtime 驗證帶 fallback。
  * **Weight-copy cache 結論**：不建議背（799.9 ms eager body 在 owner venv read-only comfy_kitchen eager int8_linear 內，vendor tree 無法 cache；92.46 % GPU-bound 下 wall~0）；`P87-WEIGHT-CACHE-DESIGN.md` 只設計 default off，**不用**。
  * **預期 B70**：wall −1.5–2.5 s（65.372→~63.0–64.0）、decode 維持 55.4 s；anchors mp4 3a4c13da／wav d5bb3569／frames 75ce3e6a；strict resets-0、一次 run、異常停手。
- 本階段目標：(1) 準備 `/tmp/xuan-xpu-p87`＋apply streaming mux patch（兩個部分；default OFF；off validated path byte-identical；與 ASYNC_IO/AUDIO_THREAD 兼容；記錄 env 互動；唔用 weight-copy cache、唔改 owner venv）；(2) **一次** gated streaming-mux run（安全）；(3) 文件/交接：`XPU_PORT_PHASE87.md`、`xpu/phase87/patches/`、`samples/p87_stream_mux/`。

---

## 2. 設定與 patch apply

### 2.1 Tree 準備（B70 `/tmp/xuan-xpu-p87`；p85 tree 原樣未改）

- `tar cf - --exclude=runs --exclude=runs_p75_anchor --exclude=__pycache__ . | (cd /tmp/xuan-xpu-p87 && tar xf -)`（從 `/tmp/xuan-xpu-p85`；23 MB 前、815 MB 含 vendor snapshot 後）。`/tmp/xuan-xpu-p85/work/xpu/phase11/p11_run.py` md5 仍為 **3b70db94…**（未改）；`/tmp/xuan-xpu-p86` 未改（`p11_run.py` cc756276…、`p86_prof*.py` 不變）。`/tmp/xuan-p87-nimnim/` = NIMNIM `p87-stream-mux/` 的 tar copy（唯讀來源；原檔 `/home/node/.orca/bots/nimnim/p87-stream-mux/` 未改）。
- tree 的 `p11_run.py`（md5 3b70db94…）先備份為 `p11_run.py.p87.orig`；`vendor_snapshot/ComfyUI/` 由 `/tmp/xuan-xpu-p86/vendor_snapshot/ComfyUI` `cp -a`（815 MB；`__pycache__` 一併帶入；`comfy/ldm/minimax/__pycache__/vae.cpython-312.pyc` 係 p86 03:48 由原版 vae.py 生成 → **run 前已刪除**〔其餘 `audio_vae`/`model` pyc 保留〕，run 時 04:34 由 patched vae.py 重生 → 証明跑的是 patched module）。`vae.py` 先備份 `vae.py.p87.orig`（md5 46834758… = owner 原值；owner 原檔 `/home/imbelliz/h3-intel/vendor/ComfyUI/comfy/ldm/minimax/vae.py` md5 仍 46834758… = 未改）。
- `runs/p82_default_res8/out/final_latents.pt` 由 p85 `cp`（sha256 **a211c114…** = anchor；md5 1b57b852…）。
- 其他：`p86_run_vae.sh.ref`、`p86_run.log.ref`（p86 參考）；`p87_run_vae.sh`、`p87_guard.sh`、`p87_consumer_unit.py`（我方的 gated runner／guard／unit）；`p87_p11_run_py.diff`、`p87_vendor_vae_py.diff`。
- **冇 build**；**冇 commit**；p85/p86/p84/p83/p82 tree 全部保留未改。

### 2.2 Patch apply（NIMNIM literal patcher；clean；記錄 drift / adapt）

**(a) Vendor hook — `p87_vendor_on_chunk_patcher.py`（md5 0f5f531a…）對 `vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py`（md5 46834758…）**

- `--check`：6 個 edit 全部 context OK（`1-sig-temporal` 1、`2-writepart-hook` 1、`3-sig-decode` 2 occurrences → first replaced、`4-noncausal-guard` 1、`5-still-guard` 1、`6-forward` 1）；**WARN: base md5 46834758… != recorded public-master value**（expected：owner snapshot 係 ComfyUI 2025-11-16 版本、patcher 用 public master 生成；per-context 係真正 gate、全中）→ **CHECK OK**。
- apply：**PATCHED**（md5 → **b30098d1b6886cc6f4f1fd6f7d34a04f**）；`diff -u` = 53 行（6 hunks）：`decode_temporal(self, z, output_buffer=None, on_chunk_finalize=None)`；`write_part` 之後 `if on_chunk_finalize is not None: … on_chunk_finalize(dec, write_pos)`；`decode(self, z, output_buffer=None, on_chunk_finalize=None)`；noncausal / still-frame 分支 `raise NotImplementedError(...)` if callback 非 None；結尾 `return self.decode_temporal(z, output_buffer, on_chunk_finalize)`。
- 同 NIMNIM draft `p87_vendor_on_chunk.patch` 一致（`p87_vendor_vae_py.diff` md5 5348995c… = 53 行）。**無 drift、無 adapt。**

**(b) Runner — `p87_p11_stream_mux_patcher.py`（NIMNIM md5 1d32d23a…）對 `work/xpu/phase11/p11_run.py`（md5 3b70db94…）**

- `--check`：6 個 edit（`0-imports`：+`inspect`、+`queue`；`1-toggle`：`_stream_req = os.environ.get("P11_VAE_STREAM_MUX") == "1"` ＋ early `fps`/`out_mp4`；`2-setup`：pre-decode setup＋`_on_chunk_finalize`＋`_mux_legacy_whole`＋`_stream_mux_job`＋`_stream_thread`＋instance-level `_decode_with_cb` wrapper；`3-fr-branch`：streaming `_fr_all` vs legacy `fr`；`4-artifacts`：numpy or torch `fr`；`5-mux`：streaming audio handoff／legacy unchanged）**全部 context OK、各恰好一次**（`--check` → `CHECK OK`；apply → `PATCHED … md5 9fafb7defdc6628f6fd4bfc910d0057f`）。
- **adapt（唯一；記錄）**：p85 runner `VENDOR = "/home/imbelliz/h3-intel/vendor/ComfyUI"` 冇 override（p86 才有 `P86_VENDOR`）→ 加 1 行（p86 diff 同款 pattern）：
  `VENDOR = os.environ.get("P87_VENDOR") or "/home/imbelliz/h3-intel/vendor/ComfyUI"  # P87: tree vendor snapshot (patched vae.py) override`
  → patched md5 **07ac259e50e7f8f739468d8f73232c74**；`p87_p11_run_py.diff`（365 行）＝ NIMNIM draft patch + 呢 1 行（diff 已存 worktree `xpu/phase87/patches/`）。
- **NIMNIM draft 本身的缺陷（P87.1）**：`_on_chunk = None`（line 220；在 `if _stream_req:` 之前）之後**從未**出現 `_on_chunk = _on_chunk_finalize`；`def _on_chunk_finalize`（line 236）只係定義；`_decode_with_cb`（line 357）傳 `on_chunk_finalize=_on_chunk` → **None** → vendor `decode_temporal` 的 `if on_chunk_finalize is not None:` 唔入 → hook 從未 fires → `_parts_q` 空 → consumer `_parts_q.get(timeout=600)` 600 s 後 `Empty`。**呢個缺陷存在喺 NIMNIM 的 `p87_p11_stream_mux.patch` 與 `p87_p11_stream_mux_patcher.py`（兩者同源）**；NIMNIM 的 static tests 只測 patcher apply／byte-identical to draft／fail-closed trip，冇 runtime exec 過 `_on_chunk` 綁定 → 冇被捉到。**我哋先 apply NIMNIM 原样（符合「先 apply 原 patch、唔盲目改」）→ run → 觀察 fallback → 靜態分析定位 → 把一行修正寫入 worktree patcher（md5 ed517639…；加一行 edit 字串）＋ scratch re-apply（p85 base＋fix＋VENDOR → md5 a9289b8c… = B70 tree runner + 1 行）；B70 tree 未改（不 retry）。**

### 2.3 靜態檢查（CPU／preflight，冇 GPU 動作）

- `py_compile` OK（owner venv：p11_run.py＋patched vae.py）；`ast.parse` OK；`GUARD: PASS`（`p87_guard.sh`；見 §0）。
- owner-venv import：`/tmp/xuan-xpu-p87/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py`（md5 b30098d1…）成功；`MiniMaxH3VideoVAE.decode_temporal` params `['self','z','output_buffer','on_chunk_finalize']`（has kwarg True）、`decode` 同、default `None` True/True。
- `torch.xpu.Event()` 由普通 Python thread construct/record/sync 成功（construct ~8.6 µs、record 58 ms 首次、sync ~1.3e-5 s）；`intermediate_device()==cpu`、`vae_device()==xpu:0`、`torch.xpu.is_available()==True`。
- `p87_consumer_unit.py`（CPU-only）：per-chunk uint8 轉換 == whole-tensor 轉換 **True**；synthetic 96×64 stream vs legacy bytes 不同（極細 frame x264 framing；file 註明；真正 1344×768 由 gated run 驗）；`xpu Event constructible True`；rc=0。
- **fail-closed trip test（CPU）**：`p87_guard.sh` 內 GPU-free pre-decode gate exercise（signature gate passes；Event constructible；intermediate cpu）→ OK。**另**：`P87_VENDOR` 指向 patched snapshot、p85 tree 未改（md5 3b70db94…）、owner vendor 未改（md5 46834758…）→ 全 OK。
- **冇 GPU 動作**（只有 `torch.xpu.Event()` construct／record 在 idle queue 上，無 kernel launch；`xpu-smi` 只讀）。
- **量度缺口（誠實）**：本階段冇 p86 profiling hooks（p85 tree 派生），所以冇 decode 內部 span；streaming 路徑未成功，故冇 stream-mux 的 overlap/timing 數據（consumer `mux_s`、`t_stream_mux_consumer_s` 未寫入 — 見 §3 附註）。

---

## 3. B — 唯一 gated streaming-mux run

### 3.1 指令／安全 envelope（同 Phase 83–86 的 `p8x_run_vae.sh`）

- `p87_run_vae.sh <tag> <timeout_s>`：baseline gate（resets/oops/oom/zombies 必須 0，否則 exit 4、唔跑；「baseline not clean」）→ 2 s xpu-smi sampler ＋ 2 s host MemAvailable sampler → `timeout -k 45 --signal=INT 900` → `p11_run.py --stage vae --te-dir $R/te_124f --out-dir $RUN/out --latents-pt $R/runs/p82_default_res8/out/final_latents.pt --frames 124 --width 1344 --height 768 --seed 4242 --name xuan_p87_$TAG` → `snap after` → before/after gate → PASS/FAIL；**no retry**。exports（**喺 env snapshot 之前**）：`PYTHONUNBUFFERED=1 P87_VENDOR=$R/vendor_snapshot/ComfyUI P11_VAE_STREAM_MUX=1 P11_VAE_TIMERS=1 P11_VAE_ASYNC_IO=1 P11_VAE_AUDIO_THREAD=1`；`P86_VAE_DECODE_PROF` unset（冇 profiling）、`P11_ATTN_MICRO`/`P10_VSCALE` unset。
- 單 process／queue／handle（before/after `pgrep p11_run.py` = 0）；timeout 900 s INT＋45 s grace；VRAM < 28 GiB（peak 6,329 MiB）；host RAM headroom（avail min 24,682 MiB）；單 xpu-smi 2 s sampler＋host MemAvailable 2 s sampler；before/after gate；**冇 retry**。
- **env 互動（實際）**：`P11_VAE_STREAM_MUX=1`＋三 p85 toggle ON（推薦組合，對應 NIMNIM 互動矩陣「STREAM_MUX 1×ASYNC_IO 1×AUDIO_THREAD 1」）。`P11_VAE_STREAM_TIMEOUT_S` unset → default 600 s（**呢個就係今次 fallback 的 600 s**；見 §3.3）。`P11_VAE_TIMERS=1` 使 `_seg` 有 `t_uint8_d2h_s` 等；`P11_VAE_ASYNC_IO=1` 使 artifact thread 啟動（但 streaming 分支要求 `_fr_all_ready`；見 patch 3-fr-branch）；`P11_VAE_AUDIO_THREAD=1` 使 audio thread 1.8 s 喺 decode 尾後 overlap artifact；streaming 成功時 consumer 要等 audio 結果（`_audio_q.get`）才 encode aac。**任何 (`P11_VAE_STREAM_MUX=0`，任意) 組合 = p85 legacy 路徑 byte-identical**（patch 全部喺 `if _stream` guard 內；無條件新增只有 stdlib imports、env read、early `fps`/`out_mp4` 計算）。本階段冇跑 default-off（p85/p86 已驗證 default-off = anchors；本階段只一次 streaming-on run）。
- **fail-closed 行為（今次實際觸發）**：consumer 的 `_parts_q.get(timeout=600)` 於 decode 完（55.4 s）後 ~544.7 s（= 600 − 55.4 附近）raise `queue.Empty` → `_stream_state["err"]` → main 喺 `t_uint8_d2h_s` block 見 `_stream_state["err"]` → `stream_mux FAILED -> legacy whole-file fallback: Empty()`（print）→ `timings["stream_mux_fell_back"]=True` → `fr = (frames.clamp(0,1)*255).round().to(torch.uint8).cpu()`（legacy）→ `os.remove(out_mp4)`（partial streaming file 被丟棄）→ `_mux_legacy_whole(fr, audio_wav)`（exact legacy copy，AAC 只有當 audio 有）→ `timings["mux_s"]` 1.6212。**冇壞檔；mp4/wav/frames/previews 全部 == anchors。** 為什麼 consumer 會 timeout 而唔係 600 s 後自動 retry？— patch 設計係 fallback 一次，冇 retry（正確）。**注意**：consumer thread 在 `_parts_q.get` 上阻塞 600 s 期間，GPU idle、VRAM 保持 6,109–6,296 MiB（decode 後的 `frames` 仍在 xpu/?? — 實測 mon VRAM 一直 6,109/6,296 直到結尾；`frames` = `vvae.decode` 回傳的 tensor 仍活喺 main scope）。**安全**：度 600 s 閒置係因為 fail-closed timeout default 太長、非 crash；冇 reset／Oops／OOM／zombie；healthy 3。
- **性質判定**：呢個 run **唔係** streaming 成功的量度：`enabled` 後 consumer 從未有 chunk → 冇 overlap；wall 610 s = 55.4 decode＋544.7 wait＋~2 mux＋~6 artifact join/其他（wall−total 3.749 s：thread 尾數/join/print）。所以 **G4/G5/G9/G10 判 FAIL**（見 §0 table）。

### 3.2 結果

| 項目 | Phase 83 | Phase 84 | Phase 85 B1 | Phase 86 | **p87（本次，streaming on，fallback）** | Δ vs p86 |
|---|---:|---:|---:|---:|---:|---:|
| wall_s（runner） | 70.968 | 68.860 | 65.747 | 65.372 | **610.054** | +544.68 |
| total_s（timings_vae） | 69.624 | 67.579 | 62.208 | 61.613 | **606.305** | +544.69 |
| video_vae_load_s | 0.175 | 0.116 | 0.171 | 0.172 | **0.175** | +0.003 |
| video_vae_decode_s | 55.526 | 55.417 | 55.415 | 55.407 | **55.436** | +0.029（OK） |
| audio_vae_decode_s | 1.833 | 1.816 | （thread 1.812） | （thread 1.807） | （thread **1.800**） | −0.007 |
| mux_s | 1.747 | 1.701 | 1.632 | 1.585 | **1.621**（legacy fallback） | +0.036 |
| **timings gap**（total − decode − aload − adec − mux − vload） | 9.992 | 8.452 | 3.027 | **2.569** | **547.25** | +544.68（= consumer 600 s timeout 淨值） |
| t_uint8_d2h_s | — | — | 0.385 | 0.414 | **545.126** | +544.71 |
| wall − total | 1.343 | 1.281 | 3.539 | 3.759 | **3.749** | −0.010 |
| VRAM peak / avg (MiB) | 6,296 / 5,590 | 6,296 / 5,763 | 6,296 / 5,483 | 6,329 / 5,561.7 | **6,329 / 6,090.3** | 0 / +528.6（VRAM 在 600 s 閒置期一直保持 6,109） |
| host avail min / max (MiB) | 24,796 / 29,065 | 25,769 / 29,072 | 23,959 / 29,021 | 24,610 / 29,047 | **24,682 / 29,082** | — |
| power peak / avg (W) | 253 / 203.4 | 252 / 206.8 | 252 / 207.8 | 254 / 211.3 | **253 / 76.9** | avg 大跌（GPU 只熱 ~58 s） |
| core / mem temp peak (°C) | 57 / 66 | 56 / 66 | 56 / 66 | 56 / 64 | **56 / 64** | — |
| util peak / avg | 100 / 77.8 | 100 / 79.4 | 100 / 77.5 | 100 / 81.4 | **100 / 9.5** | avg 大跌（同上） |
| resets / oops / oom / zombies | 0→0 | 0→0 | 0→0 | 0→0 | **0→0 / 0→0 / 0→0 / 0→0** | — |
| healthy | 3→3 | 3→3 | 3→3 | 3→3 | **3→3** | — |
| mon / host samples | 32 / 37 | 31 / 36 | 30 / 34 | 30 / 34 | **262 / 305**（~610 s 的 2 s 取樣） | — |

**p87 `p84_segments`（`timings_vae.json`）：**

| segment | s | 解釋 |
|---|---:|---|
| t_load_latents_s | 0.0094 | `torch.load(final_latents.pt)` |
| t_comfy_import_s | 1.7588 | cumulative from t_total0（load＋comfy import）→ import only **1.7494** |
| t_video_load_s | 0.1749 | safetensors load＋VAE construct |
| t_decode_s | 55.4357 | `vvae.decode`（＋ `torch.xpu.synchronize()` when TIMERS=1） |
| **t_uint8_d2h_s** | **545.1255** | **streaming 失敗路徑：`_fr_all_ready.wait(0.5)` 等到 consumer timeout（600 s）→ 再 legacy uint8 轉換**；其中 544.7 s 係純等 |
| t_audio_load_s | 0.0738 | audio thread |
| t_audio_decode_s | 1.8001 | audio thread |
| t_av_import_s | 0.0 | streaming 分支 pre-decode 已 `import av`；`_mark("t_av_import_s")` 唔行（0.0） |
| t_mux_s | 1.6212 | legacy `_mux_legacy_whole`（失敗後重 mux） |
| t_np_save_s | 4.8705 | artifact thread（streaming 失敗 → `fr` legacy torch → `fr.numpy()` 路徑；與 p86 一致） |
| t_previews_s | 1.0827 | artifact thread |

**Gap 分解（p87，547.25 s）**：comfy import（1.7588 − 0.0094）1.7494 ＋ frames→uint8 545.1255（其中 consumer 等待 544.7＋legacy uint8 0.41）＋ av import 0.0 ＋ residual ≈ 0.38 → **sum 547.25**（總量 ≈ 600 s timeout 的影響；同 p86 的 2.569 相比全部由 timeout 造成）。

**Stream-mux 相關**：`timings["stream_mux_fell_back"] = true`；**`timings["stream_mux"]` 冇寫入**（patch 只在 `_stream` 成功分支寫；failure 分支冇寫 → key absent；schema 不完整，見 §0 G9 FAIL）；`_seg["t_stream_mux_consumer_s"]` 寫成 `None`（`_seg["t_stream_mux_consumer_s"] = None if err else …`），但 timings_vae.json 的 `p84_segments` 冇呢個 key（`None` 寫入 `_seg`？見 §3.4 附註）。**所以冇 overlap／拷貝／encode 時間數據**（consumer 未 encode 過任何 frame；`mux_s` 係 legacy fallback）。
- **consumer 等待期間 GPU 狀態**：util 0 %、power 58–62 W、temp 44 °C、VRAM 6,109 MiB（decode 後保持，直到結尾）；即係冇任何 device 工作（良好——證明 decode 已完成、consumer 只係 host 等 queue 空轉）。
- **mon 時間線（相對 t0）**：~4.6–57.3 s util 100 %／power 243–250 W（decode 窗）；57.3 s 之後 util 0／power ~59 W／temp 44 °C 到 606 s；最後 606.0 s util 89／power 107 W（artifact／join／收尾）；→ **完全符合「decode 55.4 s 完、之後 544.7 s 等、最後 mux／join」**。

### 3.3 輸出 parity（byte-level；fallback 路徑）

| artifact | sha256 | 對 anchor |
|---|---|---|
| `xuan_p87_p87_stream_mux_124f.mp4` (5,429,415 B) | **3a4c13dad9d8416860637d7f26287352b2ee2d1dddb29ee95303b06378f0f0e1** | = p83/p84/p85/p86 anchor ✓ |
| `.wav` (662,444 B) | **d5bb3569ade45bfb6bd202b973345b192b41266c2040005d462b4ab7cbb6f07d** | = anchor ✓ |
| `frames_uint8.npy` (383,975,552 B；留 B70) | **75ce3e6abce2bb6de572dac304f06d9cc50ce9fe21c96e4198dc3376feeb3dc4** | = anchor ✓ |
| preview_000.png | 2e37249472eca6d617dc57d93614164e95905293cb50c4ca5be2ed36425e5c00 | = anchor ✓ |
| preview_031.png | e6eed331ebe4479bbfc22f6eefbc6d77826b26bf31c441ae4d6851fb3f090055 | ✓ |
| preview_062.png | ec59a466118193d75f720b08ba7f1932c09a14ed95e8f40a604f3649904bcbc0 | ✓ |
| preview_093.png | 5284dc114e094e8efdff546b2c689f8c280e55269f33415fb83cc950851c354e | ✓ |
| preview_123.png | a0b78a1d19eb65a791357ac12770f5216c8839a15e3e795ccc83d7ca20b0c34c | ✓ |

→ **fail-closed fallback 完全正確**（partial file 丟棄、legacy 重 mux、輸出 1 byte 不差）；**但呢個唔係 streaming 路徑的 parity**（streaming 未成功 encode 過任何 chunk）。frame-exact gate 唔需要（byte 已 identical）。gold parity gate（relL2 ≤ 0.0387／cos ≥ 0.9994）不變（same pixels → same frames → same gold gate）。

### 3.4 附註（誠實）

- **`timings["stream_mux"]` absent**：patch 的 streaming failure 分支只設 `timings["stream_mux_fell_back"]=True`（5-mux edit 的 `if _stream_state["err"]:` 分支之内），冇寫 `timings["stream_mux"] = {…}`（嗰個只在 success 分支）→ G9 部分 FAIL。**修正建議（Phase 88，可順手）**：failure 分支也寫 `timings["stream_mux"] = {"enabled": True, "fell_back": True, "frames": None}`。
- **`_seg["t_stream_mux_consumer_s"]`**：5-mux edit 有 `if _timers: _seg["t_stream_mux_consumer_s"] = None if err else mux_s`；但 timings_vae.json 的 `p84_segments` 冇呢個 key（`None` 寫入正常？— 可能 `_mark`/dump 次序或 patch 在 flush 後才設 → 本 run 未出現；小瑕疵，非重要）。
- **為什麼 consumer 唔知 decode 已完**：consumer 阻塞在 `_parts_q.get(timeout=600)`；decode 完成時冇 sentinel 放入 queue（patch 設計：consumer 只靠 `_fr_all_ready.set()` 在 `while s < _t_frames` 完成之後才 set → 但佢要先拿到所有 chunks）→ 如果一個 chunk 都冇（P87.1），consumer 要到 timeout 才知。**Phase 88 改進（可選）**：main 在 decode 後若 consumer 仲係空，可以 `_parts_q.put(None)` sentinel 令 consumer 立即 fail-fast（唔好等 600 s）→ 令 fail-closed 快好多（wall 唔會爆）。或者 reduce `P11_VAE_STREAM_TIMEOUT_S` default。呢兩樣係設計改善，唔係今次必需。
- **為什麼 decode 冇變慢（55.436 vs 55.407）**：consumer 只在等 queue、冇 kernel；vendor hook `if on_chunk_finalize is not None:` 未入（None）→ decode 同 p86 一樣。所以 G3 PASS。
- **「streaming 有啟用」的証據**：log `stream mux: enabled (frames=124, 1344x768, chunks via on_chunk_finalize)`（表示 pre-decode gate 通過：signature 有 kwarg、decode_output_shape 124×768×1344、av import OK、queue 建立、consumer thread 起動、instance wrapper 裝上）；`t_av_import_s=0.0`（pre-decode import av 生效）；consumer traceback 在 line 299（`_parts_q.get` timeout）→ 即 consumer 有啟動；decode 55.436 s 正常 → wrapper 有效（`_decode_with_cb` 呼叫成功、kwargs 接受 `on_chunk_finalize=None`）；`_stream_state["err"]` 有 `Empty()`。**冇任何 chunk 到 queue** = hook 冇 fire = on_chunk_finalize 係 None = P87.1。**（另一可能性：hook fire 但 `write_pos` <= s 全部 continue？— 不会：第一次 part `write_pos` 18 > 0 → 會處理；而且 `_parts_q` 係空前提係 hook 從未 put。唯一符合同時所有 log 的解釋係 `_on_chunk=None`.)**
- **hook 唔會因 vendor 分支而跳過**：本 checkpoint 非 noncausal（`sd.py` 建構時 `noncausal = "decoder.blocks.0.scale1" in sd` → False：safetensors 有 `decoder.transformer_blocks.*`、冇 `decoder.blocks.0.scale1`）；`still_frame=None`（metadata `h3_t1_direct` 唔存在）；`z.shape[2]=37 != 1` → `decode` 行 `return self.decode_temporal(z, output_buffer, on_chunk_finalize)` 直接 forward（就算 None）→ 到 `decode_temporal` 內 `while` 7 個 write_part 呼叫；hook 在 `write_part` 內 `if on_chunk_finalize is not None:` → None 時跳過。**如果 callback 真係傳入，7 次 `_on_chunk_finalize(dec, write_pos)` 會 put 7 個 (ev, dec, write_pos) 到 `_parts_q`**（write_pos 18,35,52,70,88,106,124）。→ **所以 P87.1 修正後預期即可運作**（但需 B70 驗證；本階段不跑）。
- **fallback 路徑中 `_mux_legacy_whole` 用到 `audio_wav`（tensor）**：可以（`fr_src.shape[0]`=124；`a = wav_src[0].float().clamp(-1,1)`）。**streaming 失敗後** audio 嘅 `audio_wav` 變 legacy tensor（來自 audio thread join）；正確。
- **streaming 成功時的 mux_s 含意**：`_t_sm` 到 container.close() 全程（decode 窗內開始）→ 1.5–2 s（overlap 了）；唔係 wall 的 mux 時間；schema 保留 key 給 collectors。
- **本 run 的 wall−total 3.749 s** 同 p86 的 3.759 幾乎一樣（artifact thread join＋torch import 等殘差）→ 正常。
- **此 run 冇 p86 profiler**（`P86_VAE_DECODE_PROF` unset、tree 冇 p86 hooks）；所以 decode 內部 span 缺（同 p85 一樣只知道總 decode 55.436）。

---

## 4. P87.1 根因與一行修正

**根因（NIMNIM runner patch 缺陷；vendor hook 與其餘一切正常）**：
- patched runner line 220: `_on_chunk = None`（初始化）；line 236: `def _on_chunk_finalize(dec, write_pos): …`（定義，**從未賦值給 `_on_chunk`**）；line 357: `return _orig_fsm_decode(z, output_buffer=output_buffer, on_chunk_finalize=_on_chunk)` → 傳 **None**。
- vendor `decode_temporal(..., on_chunk_finalize=None)`: `if on_chunk_finalize is not None: on_chunk_finalize(dec, write_pos)` → **唔行**（default None = byte-identical 的保證在此時反而令 hook 靜默跳過）。
- consumer: `ev, dec, pos = _parts_q.get(timeout=_stream_timeout_s)`（default 600 s）→ Empty → traceback → `_stream_state["err"]`；main：`stream mux FAILED -> legacy whole-file fallback` → `os.remove(out_mp4)` → `_mux_legacy_whole(fr, audio_wav)`。
- **NIMNIM 的靜態測試冇捉到**：只測 patcher apply / 產物 == reviewed draft / fail-closed trip test；冇 exec `_decode_with_cb`＋`_on_chunk_finalize` 的綁定。
- **證據**：line 220/236/357（grep）；consumer traceback line 299（`queue.Empty`）；`stream_mux_fell_back: true`；decode 55.436（wrapper 有效）；log `enabled`；t_av_import 0.0；mon 時間線（decode 窗 → 544.7 s 閒置）。

**修正（一行）**：在 `_decode_with_cb` 之前（`_orig_fsm_decode = _fsm.decode` 之後）：
```python
        _on_chunk = _on_chunk_finalize  # P87.1 fix: the callback must be bound (was left None -> hook never fired)
```
- 已入 worktree `xpu/phase87/patches/p87_p11_stream_mux_patcher.py`（md5 **ed51763953eae8c58a66bf74be212336**；只加一行 edit 字串；`--check`、apply 在 local scratch 跑過：p85 base 3b70db94… → md5 **22ef3e8e…**（無 VENDOR 行）／加 VENDOR 行 → **a9289b8c…** = **B70 tree runner 07ac259e… + 1 行**（scratch 檔已存 `xpu/phase87/patches/p11_run.py.p87.1.fixed.scratch`，md5 a9289b8c…）；AST OK。
- **未 apply 到 B70 tree、未再跑 GPU**（Phase 87 一次 run 規則；NIMNIM VERIFICATION 的 stop condition 「`stream_mux_fell_back=true` → 輸出 legacy-valid，但 P87 claim = streaming did not hold; report and stop」）。B70 `/tmp/xuan-xpu-p87/work/xpu/phase11/p11_run.py` 仍是 07ac259e…（原样）；修正在 worktree patcher 內等 Phase 88 apply。
- **Phase 88 行動（建議）**：B70：`cp work/xpu/phase11/p11_run.py work/xpu/phase11/p11_run.py.p87.1.orig`（現 07ac259e…）→ 手動加一行（或 `sed -i` 加在 `_orig_fsm_decode = _fsm.decode` 之後）→ md5 a9289b8c… → `py_compile`＋AST → 再一次 gated run `p87_stream_mux_124f_b`（同 env、同 envelope、timeout 900 s、單 process；`P11_VAE_STREAM_TIMEOUT_S` 可設細少少如 120 以免再爆 wall）→ 驗 G1–G10（特別 G2 `enabled` 無 `FAILED`、G4 wall ≤63.9、G5 mp4 3a4c13da… 或 frame-exact、G9 timings 有 `stream_mux`）。如成功 → 記錄 wall/total/decode/mux/gap、stream-mux overlap 時間；再考慮是否 default ON（要另驗 default-off byte-identical＋4 combos）。如再失敗 → 終止 streaming 路線。

---

## 5. 可省空間（更新；誠實）

| leverage | 量度基礎 | 可能省（上界） | 風險／難度 | 評價 |
|---|---:|---|---|---|
| (h) streaming chunked mux（P87 修正後） | 可移出 critical path 的 serial post-decode video chain = t_uint8_d2h 0.414 ＋ mux 1.585 ≈ 2.0 s，減 consumer 尾段（last chunk encode＋flush＋aac＋close ≈ 0.2–0.4 s） | **−1.5–2.5 s wall**（預期 wall 65.4 → 63.0–64.0；total 61.6 → 59.3–60.3）；**今次未成功（P87.1）** | 中：已寫好的 patch＋一行修正；要 B70 再驗（Phase 88） | **Phase 88 首要候選**（唯一已寫好的 lever；成功與否取決於再一次 gated run） |
| (a) eager int8_linear 的 per-call weight `.to().contiguous()`＋`weight.T.contiguous()` | enqueue 799.9 ms（算術差）；device 側 `_to_copy` 可能更多 | ≤0.8 s enqueue；device 或更多 | 要改 comfy_kitchen（owner venv 唯讀）或 vendor `ops`；VRAM ＋~3.6 GB（peak 仍 < 10 GiB）；parity 風險低 | 可行但要 vendor-touch（Phase 88/89） |
| (b) activation 量化＋rotation＋input_act（device） | enqueue 1.537 s；device 側 `aten::mul` 1,529 ms、`_to_copy` 2,120 ms per chunk（profiled） | 估 ~2–4 s device（fused kernel 或 torch.compile） | 高：owner venv 唯讀／inductor XPU 成熟度／parity | 最大潛力、最難 |
| (c) int8 GEMM `_int_mm` | device ~6.9–8.4 s | — | 已 int8 tensor core；無 lever（除非換 library） | 無 |
| (d) SDPA | 2.57 s（4.6 %）；FLASH standalone 0.446 vs 0.731 ms → ~1.0 s 上界 | ≤1.0 s | 已 rejected（Phase 85）；float-order 變、效益 < noise 2 s | 唔做 |
| (e) rms_rope | device ~4.86 s | — | 已 fused ck kernel | 無明顯 lever |
| (f) tile/batch 調優 | 已否決（tile-batch 8／tile enlargement negative） | — | — | 唔 repeat |
| (i) C++ VAE path | standalone 274.85 s（Phase 29） | — | 另立 milestone | 非短期 |
| (j) output_buffer／intermediate_device 的 D2H | 未知 | 未知 | research | Phase 88 可查 |
| (k) audio VAE decode on CPU inside audio thread during decode（NIMNIM NOTES §1.7） | audio 1.8 s 可被 overlap（hide） | 最多 ~−1.8 s（若 CPU audio parity OK、同 decode 唔爭 device） | 需 parity／VRAM／時間檢查；Phase 29 證據 CPU audio ≈ GPU ±3 % | Phase 88/89 候選（前置：streaming 成功） |

**結論**：現時已達 **VAE stage 61.6 s（p86 total）／wall 65.4 s**；streaming mux（修正後）預期 **total 59.3–60.3 s／wall 63.0–64.0 s**（尚未成立）；decode 55.4 s 係 GPU-bound floor（92.46 % device），≤48–54 s 仍需 decode device 工作 −7–13 s（無安全 lever）→ **Roadmap M1.4 誠實 re-scope：目標「VAE stage ≤ 57–58 s」需 streaming＋audio-CPU / 其他；現時實測 floor = 61.6 s（p86）、修正後 streaming 預期 ~59.3–60.3 s**。

---

## 6. Phase 88 建議（優先序）

1. **P87.1 一行修正 + 再一次 gated streaming run**（最高優先、低風險）：B70 `/tmp/xuan-xpu-p87/work/xpu/phase11/p11_run.py` 加 `_on_chunk = _on_chunk_finalize`（md5 a9289b8c…）；建議同時 (a) reduce timeout（`P11_VAE_STREAM_TIMEOUT_S=120`）or (b) sentinel on decode-end（Phase 88 可順手 patch），免再爆 wall；同 envelope（900 s、單 process、gate）→ G1–G10；成功 → streaming 落地，wall 預期 63–64 s、decode 55.4、mux overlap（`stream_mux.mux_s` ~?）；再考慮 default ON（另驗 default-off byte-identical＋4 combos）。失敗 → 終止 streaming 路線。
2. **Roadmap M1.4 re-scope**：VAE stage ≤48–54 s 不現實（decode 55.4 s floor）；建議「≤60–62 s」（已達 61.6；streaming 後 59–60）。或另立 milestone 投資 decode device 工作（torch.compile／fused int8 linear）。
3. **M2 xuan-serve／Plato**（roadmap 下一個 milestone）、**M3 Spectral／Cache**、**M4 XeTLA**。
4. **torch.compile／eager int8 path 研究**（Phase 86 §5 (b)；device 側最大項；要 inductor XPU 驗證＋parity）。
5. **可選**：audio VAE CPU-in-thread（hide 1.8 s；需 parity 驗證）；output_buffer D2H 線索。

---

## 7. 檔案 / 交接

- 報告：`XPU_PORT_PHASE87.md`（本檔）。
- patches（`xpu/phase87/patches/`）：`p87_p11_stream_mux_patcher.py`（**修正版** md5 ed517639…；NIMNIM 原 1d32d23a…）、`p87_vendor_on_chunk_patcher.py`（0f5f531a…）、`p87_p11_stream_mux.patch`（NIMNIM draft 917943df…，含 P87.1 bug）、`p87_vendor_on_chunk.patch`（2a391879…）、`p87_p11_run_py.diff`（6dfa2756…；B70 tree 實 diff＝NIMNIM edits＋P87_VENDOR＋P87.1 未 apply）、`p87_vendor_vae_py.diff`（5348995c…）、`P87-WEIGHT-CACHE-DESIGN.md`（0fb2e614…）、`p11_run.py.p87.1.fixed.scratch`（a9289b8c…；B70 runner＋1 行 fix）、`README-PHASE87.md`。
- samples（`samples/p87_stream_mux/`）：
  - `scripts/`：`p87_run_vae.sh`（74a78665…）、`p87_guard.sh`（5831460d…）、`p87_consumer_unit.py`（f33377d8…）、`p82_mon_summ.py`。
  - `runs/p87_stream_mux_124f/`：`run.log`、`timings_vae.json`、`env_snapshot.txt`、`gate.log`、`mon.log`、`host_mem.log`、`mon_summary.json`、`rc.txt`、`wall.txt`、`out/`（mp4 5,429,415 B、wav 662,444 B、5 previews、timings_vae.json）。**大檔 frames_uint8.npy（384 MB）留 B70 `/tmp/xuan-xpu-p87/runs/p87_stream_mux_124f/out/`（唔入 git）。**
  - `README.md`。
- B70 保留：`/tmp/xuan-xpu-p87`（tree：p85 copy＋workspace；`p87_run_vae.sh`、`p87_guard.sh`、`p87_consumer_unit.py`、`p87_p11_run_py.diff`、`p87_vendor_vae_py.diff`、`vendor_snapshot/`（patched vae.py b30098d1…；`vae.py.p87.orig` 46834758…）、`runs/p87_stream_mux_124f/`、`p87_tmp/`、`.p87.orig`、`p86_run_*ref`）；`/tmp/xuan-p87-nimnim/`（NIMNIM p87 artifact 唯讀 copy）；`/tmp/xuan-xpu-p85`、`p86`、`p84`、`p83`、`p82`、`p81`、`p75`… 保留未改。
- **未 commit**；工作樹新增：`xpu/phase87/patches/`、`samples/p87_stream_mux/`、`XPU_PORT_PHASE87.md`；既有 `xpu/phase11/p11_run.py`（5e63083b…）未改。

---

## 8. 合規 checklist

- [x] p87 tree 由 p85 copy；p85/p86/p84/validated tree 未改；worktree 原檔未動（只加新檔）；bot-2/NIMNIM 原檔唯讀（NIMNIM patcher 的 copy 放 `/tmp/xuan-p87-nimnim/`）；未 commit；未傳私密資料。
- [x] env-gated（`P11_VAE_STREAM_MUX=1`；default OFF）；patch apply clean（vendor 6/6、runner 6/6 context，`--check` OK）；唯一 adapt：`P87_VENDOR` 一行 override（記錄）；**vendor 原檔未改**（snapshot 唯讀 copy；md5 = owner 原值；owner 原檔 md5 46834758… 不變）；`P87.1` 一行修正已入 worktree patcher（未 apply 到 B70、未再跑 GPU）。
- [x] 靜態檢查：py_compile／AST／owner-venv import／GUARD PASS／consumer unit（uint8 轉換 identity True）／Event constructible／intermediate_device==cpu。
- [x] 安全：單 process／queue／handle（before/after leftover 0）；timeout 900 s INT＋45 s grace；VRAM < 28 GiB（peak 6,329 MiB）；host RAM headroom（avail min 24,682 MiB）；單 xpu-smi 2 s sampler＋host MemAvailable 2 s sampler；before/after gate；**冇 retry**；**1 gated run total**；0 reset（0→0）、0 Oops、0 OOM、0 zombie、healthy 3→3、GPU idle 228 MiB owner healthy；0 事故。
- [x] 任何 kernel launch ≤98,304 WI／SLM≤131,072 B：**無新 kernel／無新 C++／無新 SYCL**（純 Python wrapper＋torch.xpu.Event；torch-xpu 內核為 torch 內建）。
- [x] 輸出 parity：mp4/wav/frames/5 previews 全部 byte-identical to anchors（fallback 路徑）；gold parity 不變。
- [x] 文件：`XPU_PORT_PHASE87.md`、`xpu/phase87/patches/`（含 README）、`samples/p87_stream_mux/`（README）。

---

*（本檔由 Phase 87 工作 session 撰寫；所有數字取自 B70 `/tmp/xuan-xpu-p87/runs/p87_stream_mux_124f/` 的 run.log／timings_vae.json／gate.log／mon.log／host_mem.log／mon_summary.json／env_snapshot.txt／rc.txt／wall.txt 與 `samples/p87_stream_mux/` 內的拷貝；Phase 83–86 數字引自 `XPU_PORT_PHASE8x.md` 與 `samples/` 內的對應檔。未 commit。）*
