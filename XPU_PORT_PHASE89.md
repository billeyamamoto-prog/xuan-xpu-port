# XPU 第八十九階段：Phase 85/88 VAE host+streaming toggles 設為預設 ON＋一次 gated default VAE 驗證（M1.4 收尾，item 390）

日期：2026-12-26（CST 05:33–05:42；UTC 21:33–21:42）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p89`（由 `/tmp/xuan-xpu-p88` copy；**保留**）；`/tmp/xuan-xpu-p88`（validated）、`p87`、`p86`、`p85`、`p84`、`p83`、`p82`、`p81`、`p75`… 保留未改 · bot-2／NIMNIM 原檔唯讀 · 未改 owner venv／`~/h3-intel`（vendor 唯讀）／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit · **冇傳私密資料**。
環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1、oneDNN 2026.1.1、owner venv torch 2.15.0+xpu、xpu-smi 2.2.0、uptime 16:41→16:43（連續、冇 reboot）。**pre-run baseline（21:36:02 UTC）：resets=0 / Oops=0 / OOM=0 / zombies=0 / healthy=3 / GPU idle 228 MiB / 58 W / 40/40 °C / host avail 29,995,440 kB（~29,292 MiB）/ leftover p11_run=0 / xpu-smi ps nodata=1。**

> **本階段一句話**：把 Phase 85/88 的三個 VAE host／streaming toggle（`P11_VAE_STREAM_MUX`、`P11_VAE_ASYNC_IO`、`P11_VAE_AUDIO_THREAD`）在 p89 tree（由 validated p88 tree copy）的 runner 預設改為 **ON**（`os.environ.get(..., "1") != "0"`；明確 `=0` 仍可關；`P11_VAE_TIMERS` 維持 default OFF；其餘全部不變；vendor hook／P87.1 binding／fail-closed 全部 byte-identical）；runner md5 **a9289b8c… → a0e85412…**（只改 toggle 區塊：5 舊行 → 7 新行）；靜態檢查全過（`GUARD: PASS`＋`STATIC-RUNNER-CHECK: PASS`）；**一次** gated default VAE run（**不設任何 `P11_VAE_*` env**，`p89_vae_default_124f`）：**rc=0**、**streaming 成功（`enabled: true, fell_back: false, frames: 124`）**、**wall 61.710 s**（p88 61.646 → +0.064 s、p86 65.372 → −3.662 s）、**total 60.405 s**（p88 60.345 → +0.060、p86 61.613 → −1.208）、decode **55.465 s**、`mux_s` **57.8674**（consumer 全程與 decode 重疊）、VRAM peak **6,296 MiB**、host avail min **24,945 MiB**、power peak **251 W**、core **56 °C**／mem **64 °C**、util peak 100 %／avg 83.4 %；resets **0→0**／Oops 0→0／OOM 0→0／zombies 0→0、healthy 3→3；**輸出 byte-identical anchors**（mp4 3a4c13da…、wav d5bb3569…、frames 75ce3e6a…、5 previews 全中）→ **default 行為＝Phase 88 streaming 路徑，快速且 byte-identical；default ON 成立**。**0 事故、0 retry、1 gated run total**。**唯一註記**：p89 gate 腳本沿用 p88 的 `p84_segments` 檢查，而 TIMERS 在新 default 係 OFF → 該行 gate 顯示 `GATE: FAIL`（其他條件全過；run 本身 rc=0、invariants 全中）；已修正 p89 gate 腳本為 default-mode invariants（唔重跑）。**Roadmap M1.4 收尾**：VAE stage default（唔設 env）**~60.4 s total／~61.7 s wall**；下一步 **M2 xuan-serve／Plato Keys、M3 Spectral／Cache、M4 XeTLA**。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 390，Roadmap M1.4 收尾）** | (1) 從 `/tmp/xuan-xpu-p88` copy 到 `/tmp/xuan-xpu-p89`（不改 validated tree／worktree／bot-2／NIMNIM 原檔；不 commit）；把 `P11_VAE_STREAM_MUX`／`P11_VAE_ASYNC_IO`／`P11_VAE_AUDIO_THREAD` 的 unset default 改 ON（保留 fail-closed／fallback／byte-identical anchors；`P11_VAE_TIMERS` 維持 default off）；記錄 patch/diff、py_compile/AST/owner-venv import/static guard；(2) **一次** gated default VAE run（**不設任何 `P11_VAE_*` env**；timeout 900 s INT＋45 s grace；單 process/queue/handle；VRAM<28 GiB；host RAM headroom；monitor/gate）；(3) 文件/交接。 |
| **p89 tree（B70 `/tmp/xuan-xpu-p89`，保留）** | 由 `/tmp/xuan-xpu-p88` tar copy（排除 `runs/`、`p87_tmp/`、`p83_pre/`、`p82_pre/`、`p81_patchtree/`、`p81_nimnim/`、`p85_nimnim/`、`nimnim_in/`、`p87_run_console.out`、`__pycache__`；1.3 GB 含 vendor snapshot）；`work/xpu/phase11/p11_run.py.p88.orig` md5 **a9289b8c…**（= validated p88 runner，未改）；**`p11_run.py` md5 a0e85412d35e126956aa902782c81e97**（= p88 runner + default-ON flip）；`p11_run.py.p87.1.orig` 07ac259e…、`p87.orig` 3b70db94…、`p85.orig` 5e63083b… 保留帶入。`vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py` md5 **b30098d1…**（p88 不變；orig 46834758… = owner 原值）、`sd.py` fb5879f9…、`ops.py` 096aeace… 不變；owner 原檔 46834758… 不變。`runs/p82_default_res8/out/final_latents.pt` sha256 **a211c114…**（由 p88 cp）。`build/libp10dit.so` md5 7451dda5… 不變（`--stage vae` 唔 load）；**冇 build**；**冇 p86 profiling hooks**。p89 tree 附：`p89_run_vae.sh`（6cdff96b…；無任何 P11_VAE_* export）、`p89_guard.sh`（dcb849bb…）、`p89_static_runner_check.py`（81ec8fe9…）、`p89_vae_defaults_on.diff`（6cc63e45…）、`p82_mon_summ.py`、`p88_*` 原檔。 |
| **Default-ON flip（唯一改動）** | `diff -u p11_run.py.p88.orig p11_run.py` → 5 行舊 → 7 行新，全部在 toggle block（lines 177–182），冇其他改動：`_async_io = os.environ.get("P11_VAE_ASYNC_IO", "1") != "0"`、`_audio_thread = os.environ.get("P11_VAE_AUDIO_THREAD", "1") != "0"`、`_stream_req = os.environ.get("P11_VAE_STREAM_MUX", "1") != "0"`、`_timers = os.environ.get("P11_VAE_TIMERS") == "1"`（不變，default OFF）；另加註解。**md5 a9289b8c… → a0e85412…**。語意：unset→ON、`"1"`→ON、`"0"`→OFF、其他（含空字串）→ON。`P11_VAE_STREAM_TIMEOUT_S` 不變（600 s default）。P87.1 `_on_chunk = _on_chunk_finalize` 綁定、fail-closed 4 個 literal、vendor hook 全部 byte-identical。 |
| **靜態檢查（CPU／preflight，冇 GPU kernel）** | `p89_guard.sh` → **GUARD: PASS**：md5 identity ×11（p88/p87/p85 tree runner 未改；p88 tree 未改；p89 runner a0e85412…；vendor orig 46834758…；vendor patched b30098d1…；owner vendor 未改；libp10dit.so 7451dda5…）；py_compile＋AST OK（owner venv）；default-ON literals（stream_mux/async_io/audio_thread 各 1；timers default-off 1；舊 `== "1"` stream literal 0）；**P87.1 綁定次序** 12158 < 18885 < 19002 < 19120 = True；`_on_chunk = None` init 1 次；fail-closed 6 個 literal 全在（`stream_mux_fell_back`、`os.remove(out_mp4)`、`_mux_legacy_whole(fr, audio_wav)`、`stream mux: DISABLED (fail-closed`、`stream mux FAILED -> legacy whole-file fallback`、`stream consumer did not finish (join timeout)`）；diff vs p88 = 5 old + 7 new；owner-venv import patched snapshot `comfy.ldm.minimax.vae`（b30098d1…）；`decode_temporal` params `['self','z','output_buffer','on_chunk_finalize']`、`decode` 同、default None True/True；`torch.xpu.Event()` constructible；`intermediate_device()==cpu`。`p89_static_runner_check.py` → **STATIC-RUNNER-CHECK: PASS**（語意 unset/0/1/mixed；binding order；vendor hook 3 occurrences；fail-closed 路徑；AST；vendor import signature）。另直接以 Python 驗證 toggle 表達式：unset→(False, True, True, True)、all1→(True×4)、all0→(False×4)、mux0→(False,True,True,False)、empty→(False,True,True,True)。 |
| **Run 1（唯一 gated GPU run）`p89_vae_default_124f`** | `bash ./p89_run_vae.sh p89_vae_default_124f 900`（script 只 export `PYTHONUNBUFFERED=1 P87_VENDOR=$R/vendor_snapshot/ComfyUI`；**`unset P11_VAE_STREAM_MUX P11_VAE_TIMERS P11_VAE_ASYNC_IO P11_VAE_AUDIO_THREAD P11_VAE_STREAM_TIMEOUT_S`**；`P86_VAE_DECODE_PROF`/`P11_ATTN_MICRO`/`P10_VSCALE` unset；`timeout -k 45 --signal=INT 900`；單 process／queue／handle；before/after gate；no retry）。**rc=0**；**wall_s=61.710145213**；timings：video load 0.1875 / **video decode 55.4650** / **mux_s 57.8674（consumer 全程，與 decode 重疊）** / **total 60.4045**；`stream_mux: {"enabled": true, "fell_back": false, "frames": 124}`；**`p84_segments` absent**（TIMERS default OFF）；run.log 9 行、無 traceback、無 `FAILED`／`DISABLED`：`vae stage: latents (1, 24, 37, 48, 84) / (1, 32, 2, 207) … finite=True/True` → `loading video VAE` → `video VAE loaded 0.2s` → **`stream mux: enabled (frames=124, 1344x768, chunks via on_chunk_finalize)`** → `video decoded 55.5s shape=(1, 124, 768, 1344, 3) range=[0.000,1.000]` → `loading audio VAE (fp32, ComfyUI) ...` → `audio decoded 1.8s shape=(1, 165600, 2)` → `wrote …mp4 (5.43 MB) in total 60.4s` → timings JSON。**mon**：28 RAW samples（2 s 取樣）、VRAM peak **6,296 MiB**（avg 5,640.4；top3 6296×3）、host avail min **24,945**／max 29,314 MiB（32 samples）、power peak **251 W**（avg 217.0）、core **56 °C**／mem **64 °C**、util peak 100 %（avg 83.4 %）。**Gate 註記**：沿用 p88 的 `p84_segments` 檢查 → p89 script 印 `*** p84_segments missing — STOP, report ***` + `GATE: FAIL — do not retry`（exit 1）；但 **rc=0、stream_mux invariant 全中、mp4 有、無 fallback msg、resets/oops/oom/zombies 0→0、healthy 3→3**；屬 gate 腳本對 TIMERS default OFF 的相容性問題，唔係 run 失敗；已把 gate 改成 default-mode invariants 並對實際 run.log 驗證全中（見 §3.5）。**0 事故、0 retry、1 gated run total。** |
| **輸出 parity（byte-level）** | mp4 **3a4c13dad9d8416860637d7f26287352b2ee2d1dddb29ee95303b06378f0f0e1**（5,429,415 B）= anchor ✓；wav **d5bb3569ade45bfb6bd202b973345b192b41266c2040005d462b4ab7cbb6f07d**（662,444 B）✓；frames_uint8.npy **75ce3e6abce2bb6de572dac304f06d9cc50ce9fe21c96e4198dc3376feeb3dc4**（383,975,552 B；留 B70）✓；previews ×5 全中 ✓（2e372494…、e6eed331…、ec59a466…、5284dc11…、a0b78a1d…）。**→ default（唔設 env）路徑自己產生嘅 mp4，同 legacy/p85/p86/p87/p88 anchors byte-identical。** |
| **gates / health** | gate.log before（21:36:07Z：resets 0/oops 0/oom 0/zombies 0/healthy 3/avail 29,326/GPU util 0/58 W/40 °C core、40 °C mem/415 MiB〔ps nodata=1〕/leftover 0）→ after（21:37:11Z：resets 0/oops 0/oom 0/zombies 0/healthy 3/avail 28,635/util 0/90 W/50 °C core、56 °C mem/228 MiB/leftover 0）→ `RESET 0→0 OOPS 0→0 OOM 0→0 ZOMBIES 0→0`；收尾（21:37:27Z：resets 0 / oops 0 / oom 0 / zombies 0 / healthy 3 / util 0 / 59 W / 44/50 °C / GPU 228 MiB idle / avail 29,873,852 kB（~29,173 MiB）/ leftover 0）。**0 事故**。 |
| **與 Phase 85／86／88 對照** | 見 §3.2 表：p89 default（61.710／60.405／55.465）≈ p88 顯式 streaming（61.646／60.345／55.467）＋noise；vs p86 default-off（65.372／61.613）→ wall **−3.662**、total **−1.208**；decode 唔變（55.465 vs 55.467）；mux_s 57.87 = consumer overlap（同 p88 語意）；VRAM peak 6,296（vs p88 6,329）、host avail min 24,945（vs 24,731）、power 251（同）、temp 56/64（同）、util avg 83.4（vs 83.5）。**default 化之後行為＝Phase 88 streaming，冇 regression**。 |
| **結論 / 下一步** | **default ON 成立**：唔設任何 toggle env，VAE stage 行 streaming 路徑（`enabled true`、`fell_back false`、frames 124）、byte-identical anchors、0 事故；`P11_VAE_TIMERS` 維持 default OFF（要 p84_segments 就 export `=1`）；`P11_VAE_STREAM_MUX=0` 仍可回 legacy（唔係本階段重驗，屬未做 combo 矩陣）。**Roadmap M1.4 收尾**：default VAE stage **~60.4 s total／~61.7 s wall**（decode 55.465 GPU-bound floor 92 %）；下一步 **M2 xuan-serve／Plato Keys、M3 Spectral／Cache、M4 XeTLA**（roadmap 由 bot 同步）；可選剩餘：audio CPU-in-thread（hide 1.8 s，gap ~2.18→~0.3）、timeout 收緊／sentinel、combo 矩陣（=0 × 4 combos）與 fail-closed trip test、torch.compile／eager int8 path。 |

---

## 1. 背景 / 本階段目標（item 390）

- Phase 85（`XPU_PORT_PHASE85.md`）：VAE host toggles（`P11_VAE_TIMERS`、`P11_VAE_ASYNC_IO`、`P11_VAE_AUDIO_THREAD`）＋ Phase 87 streaming mux（`P11_VAE_STREAM_MUX`）原本全部 default OFF（env 開啟）。
- Phase 88（`XPU_PORT_PHASE88.md`）：P87.1 一行修正後，**一次** gated streaming-mux run（`P11_VAE_STREAM_MUX=1 P11_VAE_TIMERS=1 P11_VAE_ASYNC_IO=1 P11_VAE_AUDIO_THREAD=1`）→ rc=0、GATE PASS、streaming 成功（`fell_back: false`, frames 124）、wall 61.646、total 60.345、decode 55.467、輸出 byte-identical anchors；並建議 Phase 89 做 default-off／combo 矩陣＋ fail-closed trip test，之後先考慮 default ON。
- **本階段（item 390）**：照單據直接做 default ON（`P11_VAE_STREAM_MUX`／`P11_VAE_ASYNC_IO`／`P11_VAE_AUDIO_THREAD` 的 unset default 改 ON；明確 `=0` 可關；`P11_VAE_TIMERS` 維持 default off；保留 fail-closed/fallback/byte-identical anchors；其他 toggles 不變），然後**一次 gated default VAE run**（不設任何 `P11_VAE_*` env）確認 default 行為＝Phase 88 快速且 byte-identical；如有相容性／toggle 互動問題則記錄並可只保留 streaming mux default ON／其他 default off 或反轉（本階段**冇需要**：3 個 toggle default ON 一齊過）。**唔做** combo 矩陣（`=0` 組合）、`=0` legacy 重驗、fail-closed trip test（呢啲係 Phase 88 建議的未做項，今次唔在範圍；已記錄為剩餘工作）。

---

## 2. 設定與 patch apply

### 2.1 Tree 準備（B70 `/tmp/xuan-xpu-p89`；由 `/tmp/xuan-xpu-p88` copy；p88 tree 原樣未改）

- `cd /tmp && tar cf - --exclude=runs --exclude=runs_p75_anchor --exclude=__pycache__ --exclude=ws_phase87 --exclude=p87_tmp --exclude=p87_run_console.out --exclude=p83_pre --exclude=p82_pre --exclude=p81_patchtree --exclude=p81_nimnim --exclude=p85_nimnim --exclude=nimnim_in -C /tmp/xuan-xpu-p88 . | (mkdir -p /tmp/xuan-xpu-p89 && cd /tmp/xuan-xpu-p89 && tar xf -)`；`mkdir -p runs/p82_default_res8/out && cp -a /tmp/xuan-xpu-p88/runs/p82_default_res8/out/final_latents.pt`（sha256 **a211c114…**）；`mkdir p89_tmp`。1.3 GB 含 vendor snapshot。
- p89 tree：`p11_run.py` 先備份 `p11_run.py.p88.orig`（md5 **a9289b8c…** = validated p88 runner）；`p11_run.py.p87.1.orig` 07ac259e…、`p87.orig` 3b70db94…、`p85.orig` 5e63083b… 一併帶入。vendor snapshot（b30098d1…／orig 46834758…）、`sd.py` fb5879f9…、`ops.py` 096aeace… 帶入不變；`build/libp10dit.so` 7451dda5… 不變。
- **`/tmp/xuan-xpu-p88` 未改**：guard 內重新確認 `p88/work/xpu/phase11/p11_run.py` md5 仍 **a9289b8c…**、p87 tree 仍 07ac259e…、p85 tree 仍 3b70db94…；`/tmp/xuan-xpu-p89` 是唯一改動樹。
- p89 tree 附帶我方檔案：`p89_run_vae.sh`、`p89_guard.sh`、`p89_static_runner_check.py`、`p89_vae_defaults_on.diff`（由 p88 tree 既有 `p88_*` scripts clone／改寫，見 §2.4）；`p82_mon_summ.py`（帶入）。
- **冇 build、冇 commit、冇改 owner venv／`~/h3-intel`／系統套件／模型／容器。**

### 2.2 Default-ON flip（唯一改動；記錄）

- **改動前**（`p11_run.py.p88.orig` = validated p88 runner，md5 **a9289b8c…**）：
  ```python
  # P84 VAE-stage toggles (draft; all default OFF -> legacy behavior when unset).
  _timers = os.environ.get("P11_VAE_TIMERS") == "1"              # per-segment timers (measurement)
  _async_io = os.environ.get("P11_VAE_ASYNC_IO") == "1"          # npy+previews on a worker thread
  _audio_thread = os.environ.get("P11_VAE_AUDIO_THREAD") == "1"  # audio load+decode on a worker thread
  _stream_req = os.environ.get("P11_VAE_STREAM_MUX") == "1"      # P87: streaming chunked mux (needs the vendor on_chunk_finalize kwarg)
  ```
- **改動**（`p89_vae_defaults_on.diff`，md5 6cc63e45…；5 舊行 → 7 新行，全部在 toggle 區塊）：
  ```diff
  -    # P84 VAE-stage toggles (draft; all default OFF -> legacy behavior when unset).
  -    _timers = os.environ.get("P11_VAE_TIMERS") == "1"              # per-segment timers (measurement)
  -    _async_io = os.environ.get("P11_VAE_ASYNC_IO") == "1"          # npy+previews on a worker thread
  -    _audio_thread = os.environ.get("P11_VAE_AUDIO_THREAD") == "1"  # audio load+decode on a worker thread
  -    _stream_req = os.environ.get("P11_VAE_STREAM_MUX") == "1"      # P87: streaming chunked mux (needs the vendor on_chunk_finalize kwarg)
  +    # P89: the Phase 85/88 VAE-stage toggles are ON BY DEFAULT (item 390). Explicitly set the env var to "0" to disable.
  +    # (P11_VAE_TIMERS stays a measurement switch, default OFF. P11_VAE_STREAM_MUX keeps its fail-closed
  +    #  fallback to the legacy whole-file mux when the vendor snapshot hook is missing or the stream fails.)
  +    _timers = os.environ.get("P11_VAE_TIMERS") == "1"              # per-segment timers (measurement, default OFF)
  +    _async_io = os.environ.get("P11_VAE_ASYNC_IO", "1") != "0"     # npy+previews on a worker thread (default ON)
  +    _audio_thread = os.environ.get("P11_VAE_AUDIO_THREAD", "1") != "0"  # audio load+decode on a worker thread (default ON)
  +    _stream_req = os.environ.get("P11_VAE_STREAM_MUX", "1") != "0" # P87: streaming chunked mux (default ON; needs the vendor on_chunk_finalize kwarg)
  ```
- **改動後**：md5 **a0e85412d35e126956aa902782c81e97**；語意（已用 Python 直接驗證）：unset → `(timers False, async_io True, audio_thread True, stream_req True)`；all `"1"` → all True；all `"0"` → all False；`P11_VAE_STREAM_MUX="0"` 單獨 → 只有 stream False；空字串 → 同 unset（ON）。`P11_VAE_STREAM_TIMEOUT_S` 不變（default 600 s）。
- **不變**：vendor snapshot `vae.py` b30098d1…（owner 原檔 46834758… 不變；`sd.py`／`ops.py` 不變）、P87.1 `_on_chunk = _on_chunk_finalize` 綁定、fail-closed 4 個 literal、`stream_mux` timings key、`P86_VAE_DECODE_PROF`、`P11_ATTN_MICRO`、`P10_VSCALE`、`libp10dit.so` 全部 byte-identical。
- **互動／初始化／thread 清理／error handling 檢查**（靜態閱讀，同 Phase 88 已驗證 code；今次只改 toggle 表達式）：
  - default ON 後 `_stream_req` 預設 True → `if _stream_req:` pre-decode 檢查 `on_chunk_finalize` kwarg（vendor b30098d1… 有）→ `_parts_q`／`_audio_q`／`_fr_all`／`_fr_all_ready` 初始化 → `_stream_thread`（daemon）起動 → `_stream = True`；decode 之後 `_on_chunk = _on_chunk_finalize` 綁定（P87.1）→ wrapper 傳 kwarg；**fail-closed**：任何 step 例外 → `_stream = False` + `stream mux: DISABLED (fail-closed -> legacy whole-file mux)`；consumer 任何 exception → `_stream_state["err"]` → `fr_all not complete` → fallback（`stream_mux_fell_back`、`os.remove(out_mp4)`、`_mux_legacy_whole`）；`_stream_thread.join(timeout=600)` + is_alive check。
  - `_async_io` default True → artifact thread（daemon）同一 behaviour 如 p88（`art_err` 仍 raise）。
  - `_audio_thread` default True → audio thread（daemon）如 p88；audio 失敗仍 legacy 語意（mp4 無 audio，rc 0）——唔變。
  - `_timers` default False → **冇 `p84_segments`**（要 export `P11_VAE_TIMERS=1` 才有）；`timings` 只有 `vae_stage`、`video_vae_load_s`、`video_vae_decode_s`、`mux_s`、`stream_mux`、`total_s`（今次 run 的實際 key）。
  - `P11_VAE_STREAM_MUX=0` 仍可明確關閉 → 走 legacy off path（p86 路徑）；唯今次**未重驗**。
  - **冇新 thread 清理問題**：threads 全部 daemon、join 全部有 timeout（600 s）；`_fr_all_ready` 用 Event；冇 lock。

### 2.3 靜態檢查（CPU／preflight，冇 GPU kernel）

- `p89_guard.sh`（dcb849bb…）→ **GUARD: PASS**（B70 實跑）：
  - md5 identity ×11：runner base 3b70db94…、p87.1.orig 07ac259e…、p88.orig a9289b8c…、p88 tree runner 未改 a9289b8c…、p87 tree 未改 07ac259e…、p85 tree 未改 3b70db94…、**p89 runner a0e85412…**、vendor orig 46834758…、vendor patched b30098d1…、owner vendor 未改 46834758…、libp10dit 7451dda5…。
  - py_compile＋AST OK（owner venv）：`work/xpu/phase11/p11_run.py`、`vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py`。
  - default-ON literal：`os.environ.get("P11_VAE_STREAM_MUX", "1") != "0"` ×1、`os.environ.get("P11_VAE_ASYNC_IO", "1") != "0"` ×1、`os.environ.get("P11_VAE_AUDIO_THREAD", "1") != "0"` ×1；`os.environ.get("P11_VAE_TIMERS") == "1"` ×1（default off）；舊 `os.environ.get("P11_VAE_STREAM_MUX") == "1"` 已唔存在。
  - **P87.1 綁定次序**：`def _on_chunk_finalize` 12158 < `_on_chunk = _on_chunk_finalize` 18885 < `def _decode_with_cb` 19002 < `on_chunk_finalize=_on_chunk)` 19120 → True；`_on_chunk = None` init 1 次。
  - **fail-closed 6 個 literal 仍在**：`stream_mux_fell_back`、`os.remove(out_mp4)`、`_mux_legacy_whole(fr, audio_wav)`、`stream mux: DISABLED (fail-closed`、`stream mux FAILED -> legacy whole-file fallback`、`stream consumer did not finish (join timeout)`。
  - diff vs p88 = 5 removed / 7 added（全部 toggle block）。
  - owner-venv import patched snapshot → `comfy.ldm.minimax.vae` md5 b30098d1…；`decode_temporal` params `['self','z','output_buffer','on_chunk_finalize']`（has kwarg True）；`decode` 同；default `None` True/True。
  - `torch.xpu.Event()` constructible（CPU-side；無 kernel）；`intermediate_device()==cpu`。
- `p89_static_runner_check.py`（81ec8fe9…）→ **STATIC-RUNNER-CHECK: PASS**（27 項全 OK）：default-ON literals、no old literal、語意 unset/all1/all0/mixed、diff 5+7、all changed lines 屬 toggle block、P87.1 綁定次序、單一綁定點、`_on_chunk = None` 仍在、wrapper 傳 kwarg、fail-closed fallback literal、pre-decode DISABLED path、vendor `if on_chunk_finalize is not None:`（3 occurrences）、`on_chunk_finalize(dec, write_pos)`、`decode_temporal` kwarg、forward、default None、AST、vendor import signature。
- **toggle 表達式語意直接驗**（Python，唔 import runner）：unset→`(False, True, True, True)`；all1→`(True, True, True, True)`；all0→`(False, False, False, False)`；mux0→`(False, True, True, False)`；empty→`(False, True, True, True)`。
- **冇 GPU 動作**（只有 `torch.xpu.Event()` construct；xpu-smi 只讀）。

### 2.4 腳本（p89 tree；由 p88 clone／改寫）

- `p89_run_vae.sh`（6cdff96b…）：由 `p88_run_vae.sh`（2fc1fd5f…）clone，改 `R=/tmp/xuan-xpu-p89`、`--name "xuan_p89_$TAG"`、env snapshot 多列 `.p88.orig` 並把 P11_VAE_* 全列 `<unset>`、**移除 4 個 `export P11_VAE_*=1` 並加 `unset P11_VAE_STREAM_MUX P11_VAE_TIMERS P11_VAE_ASYNC_IO P11_VAE_AUDIO_THREAD P11_VAE_STREAM_TIMEOUT_S`**（唔設任何 toggle env）、只 export `PYTHONUNBUFFERED=1`＋`P87_VENDOR=$R/vendor_snapshot/ComfyUI`；其餘 envelope 同 p88（baseline gate exit 4、2 s xpu-smi sampler＋2 s host MemAvailable sampler、timeout 900 s INT＋45 s grace、before/after gate、no retry）。
  - **gate 檢查（初始版，沿用 p88）**：`vae timings:`、`p84_segments`、`"stream_mux"`、mp4 存在、rc=0、resets/oops/oom/zombies 不變；→ 今次 `p84_segments` 唔存在（TIMERS default OFF）→ 印 `*** p84_segments missing — STOP, report ***` ＋ `GATE: FAIL — do not retry`（exit 1；console 見 `p89_run_console.out`）。
  - **gate 修正（run 之後，唔重跑）**：把 `p84_segments` 檢查改成 default-mode invariants：`"stream_mux": {"enabled": true, "fell_back": false, "frames": 124}`、`stream mux: enabled (frames=124`、`video decoded`、`audio decoded`、冇 `stream mux FAILED`／`stream mux: DISABLED`、mp4 存在；並對實際 `run.log` 逐條驗證 **全中**（見 §3.5）。**md5 6cdff96b… 係修正後版本**。
- `p89_guard.sh`（dcb849bb…）：由 `p88_guard.sh`（f2d9ca41…）clone，改 R、加 p88.orig/p89 md5、default-ON literals、diff count、lib md5、fail-closed 6 literal。
- `p89_static_runner_check.py`（81ec8fe9…）：由 `p88_static_runner_check.py`（5facd186…）clone，改 default-ON 檢查＋語意＋diff count。
- `p89_vae_defaults_on.diff`（6cc63e45…）：見 §2.2（同 `xpu/phase89/patches/p89_vae_defaults_on.diff`）。

---

## 3. B — 唯一 gated default VAE run

### 3.1 指令／安全 envelope

- 實際執行：`cd /tmp/xuan-xpu-p89 && bash ./p89_run_vae.sh p89_vae_default_124f 900 > /tmp/xuan-xpu-p89/p89_run_console.out 2>&1`。
- exports：`PYTHONUNBUFFERED=1`、`P87_VENDOR=/tmp/xuan-xpu-p89/vendor_snapshot/ComfyUI`；**`P11_VAE_STREAM_MUX`、`P11_VAE_TIMERS`、`P11_VAE_ASYNC_IO`、`P11_VAE_AUDIO_THREAD`、`P11_VAE_STREAM_TIMEOUT_S` 全部 `<unset>`**（env snapshot 記錄）；`P86_VAE_DECODE_PROF`／`P11_ATTN_MICRO`／`P10_VSCALE` `<unset>`。
- 命令（script 內）：`timeout -k 45 --signal=INT 900 /home/imbelliz/h3-intel/.venv-xpu/bin/python xpu/phase11/p11_run.py --stage vae --te-dir $R/te_124f --out-dir $RUN/out --latents-pt $R/runs/p82_default_res8/out/final_latents.pt --frames 124 --width 1344 --height 768 --seed 4242 --name xuan_p89_p89_vae_default_124f`。
- **env_snapshot.txt（21:36:08+08:00）**：`P87_VENDOR=…`、`P11_VAE_STREAM_MUX=<unset>`、`P11_VAE_TIMERS=<unset>`、`P11_VAE_ASYNC_IO=<unset>`、`P11_VAE_AUDIO_THREAD=<unset>`、`P11_VAE_STREAM_TIMEOUT_S=<unset>`、`P86_VAE_DECODE_PROF/P11_ATTN_MICRO/P10_VSCALE=<unset>`；`lib md5 7451dda5…`；src md5：**p11_run.py a0e85412…**、p88.orig a9289b8c…、p87.1.orig 07ac259e…、p87.orig 3b70db94…、p85.orig 5e63083b…；vendor b30098d1…／46834758…／fb5879f9…／096aeace…；latents a211c114…；python 2.15.0+xpu。
- 單 process／queue／handle（before/after `pgrep p11_run.py` = 0、`xpu-smi ps nodata=1`）；timeout 900 s INT＋45 s grace（實際 wall 61.710 s）；VRAM peak 6,296 MiB < 28 GiB；host avail min 24,945 MiB；單 xpu-smi 2 s sampler＋host MemAvailable 2 s sampler；before/after gate；**冇 retry**；**1 gated run total**。
- **fail-closed 行為（今次未觸發，但仍在）**：見 §2.2；今次 log 冇 `DISABLED`、冇 `FAILED`。

### 3.2 結果

| 項目 | Phase 83 | Phase 84 | Phase 85 B1 | Phase 86 | Phase 87（streaming on，fallback） | Phase 88（streaming OK） | **p89 default ON（本次）** | Δ vs p88 | Δ vs p86 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wall_s（runner） | 70.968 | 68.860 | 65.747 | 65.372 | 610.054 | 61.646 | **61.710** | +0.064 | **−3.662** |
| total_s（timings_vae） | 69.624 | 67.579 | 62.208 | 61.613 | 606.305 | 60.345 | **60.405** | +0.060 | **−1.208** |
| video_vae_load_s | 0.175 | 0.116 | 0.171 | 0.172 | 0.175 | 0.103 | **0.187** | +0.084 | +0.015 |
| video_vae_decode_s | 55.526 | 55.417 | 55.415 | 55.407 | 55.436 | 55.467 | **55.465** | −0.002 | +0.058（OK） |
| mux_s | 1.747 | 1.701 | 1.632 | 1.585 | 1.621 | 57.9201（consumer 全程） | **57.8674（consumer 全程）** | −0.053 | —（語意唔同） |
| stream_mux | — | — | — | — | `fell_back: true` | enabled, fell_back false, 124 | **enabled true, fell_back false, frames 124** | — | — |
| timings gap（total − decode − mux_main − load − audio） | 9.992 | 8.452 | 3.027 | 2.569 | 547.25 | 2.184 | **約 2.18**（見 §3.3；冇 p84_segments，只可粗估：total 60.405 − load 0.1875 − decode 55.465 − 其餘；mux_s 係 consumer 重疊唔計） | — | — |
| wall − total | 1.343 | 1.281 | 3.539 | 3.759 | 3.749 | 1.301 | **1.306** | +0.005 | −2.453 |
| VRAM peak / avg (MiB) | 6,296 / 5,590 | 6,296 / 5,763 | 6,296 / 5,483 | 6,329 / 5,561.7 | 6,329 / 6,090.3 | 6,329 / 5,668.1 | **6,296 / 5,640.4** | −33 / −27.7 | −33 / +78.7 |
| host avail min / max (MiB) | 24,796 / 29,065 | 25,769 / 29,072 | 23,959 / 29,021 | 24,610 / 29,047 | 24,682 / 29,082 | 24,731 / 29,288 | **24,945 / 29,314** | +214 / +26 | — |
| power peak / avg (W) | 253 / 203.4 | 252 / 206.8 | 252 / 207.8 | 254 / 211.3 | 253 / 76.9 | 251 / 216.8 | **251 / 217.0** | 0 / +0.2 | −3 / +5.7 |
| core / mem temp peak (°C) | 57 / 66 | 56 / 66 | 56 / 66 | 56 / 64 | 56 / 64 | 56 / 64 | **56 / 64** | 0 | 0 |
| util peak / avg % | 100 / 77.8 | 100 / 79.4 | 100 / 77.5 | 100 / 81.4 | 100 / 9.5 | 100 / 83.5 | **100 / 83.4** | −0.1 | — |
| resets / oops / oom / zombies | 0→0 | 0→0 | 0→0 | 0→0 | 0→0 | 0→0 / 0→0 / 0→0 / 0→0 | **0→0 / 0→0 / 0→0 / 0→0** | — | — |
| healthy | 3→3 | 3→3 | 3→3 | 3→3 | 3→3 | 3→3 | **3→3** | — | — |
| mon / host samples | 32 / 37 | 31 / 36 | 30 / 34 | 30 / 34 | 262 / 305 | 28 / 32 | **28 / 32** | — | — |

**p89 `timings_vae.json`（實際內容）：**
```json
{
 "vae_stage": true,
 "video_vae_load_s": 0.18746447563171387,
 "video_vae_decode_s": 55.46498703956604,
 "mux_s": 57.8674,
 "stream_mux": {"enabled": true, "fell_back": false, "frames": 124},
 "total_s": 60.40453577041626
}
```
- **`p84_segments` absent**：`P11_VAE_TIMERS` default OFF → 冇 segment timing（要 `P11_VAE_TIMERS=1` 才有；今次 run 冇 export，係 default 行為）。所以 **t_uint8_d2h_s／t_mux_s／t_stream_mux_consumer_s／t_audio_*／t_comfy_import_s 等今次冇數值**——只有 `mux_s` 57.8674（= consumer 全程）＋ decode 55.465 ＋ load 0.1875 ＋ total 60.405 ＋ wall 61.710。**比較時勿把 mux_s 當 legacy mux 成本**（同 p88 註記）。
- **粗估 gap**（冇 segments，唔可精確分解）：total 60.405 − load 0.1875 − decode 55.465 = 4.752（含 audio thread 全程＋comfy import＋stream consumer tail＋artifact tail＋wav/json）；同 p88 的 2.184（有 segments 精算）唔可直接比；用 wall−total 1.306 見證 artifact tail 存在。**誠實：呢個 run 冇 segment timers，所以 gap 分解只能粗估。**
- **mon 時間線（相對 t0=21:36:08 UTC）**：0 s util 0／59 W／VRAM 228；~2.3 s util 36／88 W／VRAM 3,736；~4.6 s↔~57 s util 100／power 241–251 W／VRAM 6,109（偶 6,296）／temp 48→56 °C；~58.6 s util 0／97 W／VRAM 6,109；60.4 s util 0／97 W／VRAM 6,142。→ decode 窗 ~2.5→58 s（55.5 s）util 100 與 p88 一致；之後 consumer／artifact 尾段。

### 3.3 輸出 parity（byte-level）

| artifact | sha256 | 對 anchor |
|---|---|---|
| `xuan_p89_p89_vae_default_124f.mp4` (5,429,415 B) | **3a4c13dad9d8416860637d7f26287352b2ee2d1dddb29ee95303b06378f0f0e1** | = p83–p88 anchor ✓ |
| `.wav` (662,444 B) | **d5bb3569ade45bfb6bd202b973345b192b41266c2040005d462b4ab7cbb6f07d** | = anchor ✓ |
| `frames_uint8.npy` (383,975,552 B；留 B70) | **75ce3e6abce2bb6de572dac304f06d9cc50ce9fe21c96e4198dc3376feeb3dc4** | = anchor ✓ |
| preview_000.png | 2e37249472eca6d617dc57d93614164e95905293cb50c4ca5be2ed36425e5c00 | ✓ |
| preview_031.png | e6eed331ebe4479bbfc22f6eefbc6d77826b26bf31c441ae4d6851fb3f090055 | ✓ |
| preview_062.png | ec59a466118193d75f720b08ba7f1932c09a14ed95e8f40a604f3649904bcbc0 | ✓ |
| preview_093.png | 5284dc114e094e8efdff546b2c689f8c280e55269f33415fb83cc950851c354e | ✓ |
| preview_123.png | a0b78a1d19eb65a791357ac12770f5216c8839a15e3e795ccc83d7ca20b0c34c | ✓ |

- **全部＝anchors（streaming 路徑自己產生嘅 mp4；唔需要 frame-exact secondary gate）**。mp4 size 5,429,415 B = p88 anchor；wav 662,444 B = anchor。frames npy 384 MB 留 B70 `/tmp/xuan-xpu-p89/runs/p89_vae_default_124f/out/`（唔入 git）。

### 3.4 與 Phase 85／86／88 對照（解讀）

- **default（唔設 env）行為 ≡ Phase 88 顯式 streaming**：wall 61.710 vs 61.646（+0.064）、total 60.405 vs 60.345（+0.060）、decode 55.465 vs 55.467（−0.002）、load 0.187 vs 0.103（+0.084，單次冷讀 noise）、mux_s 57.867 vs 57.920（consumer 全程，重疊 decode）；VRAM peak 6,296 vs 6,329；host avail min 24,945 vs 24,731；power 251 vs 251；temp 56/64 vs 56/64；util avg 83.4 vs 83.5。**冇 regression**。
- **vs p86 default-off**（65.372／61.613／55.407）：wall **−3.662**、total **−1.208**、decode 唔變（+0.058 noise 內）→ streaming default 化之後，p86 的 legacy serial uint8（0.414）＋mux（1.585）＋av import（0.046）唔再出現在 default 路徑。
- **p89 total 60.405** = decode 55.465（92 %）＋load 0.187＋其餘 4.75（audio 1.8 thread＋comfy import ~2.3＋consumer tail＋artifact tail＋wav/json）。**Roadmap M1.4 現時 default VAE stage：~60.4 s total／~61.7 s wall**（p88 顯式 streaming 60.345／61.646；兩者差 noise）。
- **p89 default ON 是否成立**：**是**（3 個 toggle default ON 一齊過：streaming enabled、fell_back false、frames 124、byte-identical anchors、0 事故）。**冇需要回退（唔使只留 streaming mux default ON／其他 default off）**。
- **未驗項（誠實）**：`P11_VAE_STREAM_MUX=0`（legacy off path）今次冇重跑；`P11_VAE_ASYNC_IO=0`／`P11_VAE_AUDIO_THREAD=0` 組合冇跑；fail-closed trip test 冇做（Phase 88 建議清單的未做項，今次唔在範圍）；`P11_VAE_TIMERS=1` 組合亦冇重跑（p88 已驗）。**呢啲係剩餘工作（見 §6）。**

### 3.5 Gate 註記（誠實）

- **run 本身**：rc=0、wall 61.710 s、total 60.405 s、streaming `enabled true / fell_back false / frames 124`、mp4/wav/frames/previews byte-identical anchors、resets/oops/oom/zombies 0→0、healthy 3→3、冇 traceback、冇 `FAILED`／`DISABLED` → **成功**。
- **p89 script 初始版 gate 印 `GATE: FAIL — do not retry`**（exit 1）唯一原因：`grep -q "p84_segments"`——p88 script 的檢查，假設 `P11_VAE_TIMERS=1` 已 export（p88 run 有）；p89 default 冇 TIMERS → `p84_segments` 唔存在（正確行為）。其他 gate 條件（rc=0、resets/oops/oom/zombies 不變、`vae timings:`、`"stream_mux"` key、mp4 存在、before/after snapshot）**全部通過**（呢啲喺 `GATE_OK=0` 之前逐一執行；唯一 FAIL 係 p84_segments）。
- **修正**：p89_run_vae.sh 改成 default-mode invariants（例：`grep -q '"stream_mux": {"enabled": true, "fell_back": false, "frames": 124}' run.log`、`stream mux: enabled (frames=124`、`video decoded`、`audio decoded`、冇 `stream mux FAILED|stream mux: DISABLED`、mp4 存在）；對**實際 run.log**逐條驗證全中（見 samples/README）。**冇重跑**（唔可以再跑第二個 run；run 成功就夠）。p89_run_vae.sh md5 = 6cdff96b…（修正後）。
- **誠實措辭**：因此「the gated run 的 gate 結果」= run 成功（rc=0、invariants 全中、health OK、parity OK）；`GATE: FAIL` 字樣係腳本檢查與 default TIMERS 的相容性問題，唔係 run 失敗。若未來要 gate 結果本身係 PASS，下次用修正版腳本即可。

---

## 4. 判定與 Roadmap 收尾

- **G1（rc=0、gate health）PASS**：rc 0；resets 0→0、oops 0→0、oom 0→0、zombies 0→0；healthy 3→3；before/after gate 有；左右 0 leftover。
- **G2（streaming 有行、冇 fallback）PASS**：`stream mux: enabled (frames=124, 1344x768, chunks via on_chunk_finalize)` 有；冇 `DISABLED`、冇 `FAILED -> legacy`；`timings["stream_mux"]={"enabled":true,"fell_back":false,"frames":124}`；`stream_mux_fell_back` absent。
- **G3（decode 唔變）PASS**：55.465 vs p88 55.467（−0.002）；vs p86 55.407（+0.058）。
- **G4（wall/total 同 p88）PASS**：wall 61.710（≤ 63.9 預期；≈ p88 61.646 +0.064）；total 60.405（≈ p88 60.345 +0.060）；vs p86 65.372／61.613 → −3.662／−1.208。
- **G5（mp4 byte-identical）PASS**：3a4c13da…（5,429,415 B）。
- **G6（wav/npy/previews）PASS**：d5bb3569…／75ce3e6a…／5 previews 全中。
- **G7（stream_mux consumer 重疊）PASS**：`mux_s` 57.8674 ≈ consumer 全程（decode 55.465 重疊；timeline util 100 由 ~2.5→58 s 對應）。
- **G8（VRAM/host/power）PASS**：VRAM peak 6,296 MiB（< 28 GiB）、host avail min 24,945 MiB、power peak 251 W、temp 56/64 °C、util 100/83.4。
- **G9（timings 語意）PASS with note**：`p84_segments` absent（TIMERS default OFF）→ 冇 segment 數值；timings 有 `stream_mux` key。
- **G10（default ON 行為）PASS**：唔設任何 `P11_VAE_*` env → streaming 路徑、byte-identical anchors。
- **Gate 腳本**：初始版 `GATE: FAIL`（p84_segments 檢查 vs TIMERS default OFF）→ 已修並對實際 log 驗證全中（§3.5）。

**Roadmap M1.4 收尾**：**default VAE stage ~60.4 s total／~61.7 s wall**（p88 顯式 streaming 60.345／61.646；p86 default-off 61.613／65.372）；decode 55.465 s GPU-bound floor（92 %）；streaming mux 已 default、唔再有 serial mux＋uint8 D2H 喺 default 路徑。≤48–54 s 目標仍需 decode device 工作 −7–13 s（無安全 lever）。**下一步（由 bot 同步隊列）**：**M2 xuan-serve／Plato Keys**、**M3 Spectral／Cache**、**M4 XeTLA**。

---

## 5. 剩餘 / 可選（誠實清單）

| leverage | 量度基礎 | 可能省（上界） | 風險／難度 | 評價 |
|---|---:|---|---|---|
| (a) combo 矩陣：`P11_VAE_STREAM_MUX=0`（legacy off path byte-identical）、ASYNC_IO=0／AUDIO_THREAD=0 組合、`P11_VAE_TIMERS=1` 組合 | 舊 Phase 88 建議未做；今次只驗 default（all ON, TIMERS off） | 0（驗證性質） | 低 | **未做**；要嘅話一個 run 一個 combo |
| (b) fail-closed trip test（強制 timeout／consumer raise → fallback → legacy 重 mux byte-identical） | 未做 | 0（驗證性質） | 低 | 未做 |
| (c) audio VAE CPU-in-thread（hide 1.8 s） | p88 gap 2.184（其中 audio join 1.945） | ≤−1.8 s | 需 parity／VRAM／時間檢查；p29 證據 CPU audio ≈ GPU ±3 % | **未做；最大可選殘餘**（VAE stage ~58.5 s） |
| (d) `P11_VAE_STREAM_TIMEOUT_S` default 收緊（120 s）／main 解碼後放 sentinel 令 consumer fail-fast | 今次 normal path 唔踩 timeout（default 600 s） | 0（只在 fail 情況） | 低 | 可選；未做 |
| (e) torch.compile／eager int8 path（Phase 86 §5b） | device 最大項 | 估 2–4 s（高不確定） | 高（owner venv 唯讀／inductor XPU／parity） | 長線 |
| (f) eager int8_linear per-call `.to().contiguous()`（vendor／comfy_kitchen touch） | enqueue 799.9 ms（p86） | ≤0.8 s enqueue | 要改 comfy_kitchen 或 vendor；VRAM +~3.6 GB | 待 vendor-touch |
| (g) output_buffer D2H 線索（Phase 86 §5j） | 未知 | 未知 | research | 可查 |
| (h) 其他（SDPA、rms_rope、tile/batch 調優、C++ VAE path） | 已 rejected／無 lever／另 milestone | — | — | 唔 repeat |

**結論**：**default ON 成立；VAE stage default ~60.4 s total／~61.7 s wall 已達 M1.4 誠實 re-scope（≤ 60–62 s total／≤ 62–63 s wall）**；decode 55.465 s GPU-bound floor 不變。剩餘最大可選係 audio VAE CPU-in-thread（~−1.8 s；未做）＋ combo 矩陣／fail-closed trip test（未做）＋ torch.compile／int8 path（長線）；主線轉 **M2 xuan-serve／Plato Keys、M3 Spectral／Cache、M4 XeTLA**。

---

## 6. Phase 90 建議（優先序）

1. **M2 xuan-serve／Plato Keys**（roadmap 下一個 milestone；依 `ROADMAP.md`）。
2. **M3 Spectral／Cache**、**M4 XeTLA**。
3. 可選（低風險）：combo 矩陣（`P11_VAE_STREAM_MUX=0` 一次 legacy byte-identical；ASYNC_IO／AUDIO_THREAD 各 0 一次；`P11_VAE_TIMERS=1` 一次）＋ fail-closed trip test——如果包文書或 release 要「全 combo 已驗」。
4. 可選：audio VAE CPU-in-thread（hide 1.8 s；需 parity／VRAM check）→ default VAE stage ~58.5 s。
5. 可選：`P11_VAE_STREAM_TIMEOUT_S` default 收緊／sentinel。
6. 長線：torch.compile／eager int8 path、output_buffer D2H 線索。

---

## 7. 檔案 / 交接

- 報告：`XPU_PORT_PHASE89.md`（本檔）。
- patches（`xpu/phase89/patches/`）：`p89_vae_defaults_on.diff`（6cc63e45…）、`README-PHASE89.md`。vendor hook／p87 diff 等見 `xpu/phase87/patches/` 與 `xpu/phase88/patches/`（未改）。
- samples（`samples/p89_vae_default/`）：
  - `scripts/`：`p89_run_vae.sh`（6cdff96b…；修正後）、`p89_guard.sh`（dcb849bb…）、`p89_static_runner_check.py`（81ec8fe9…）、`p89_vae_defaults_on.diff`（6cc63e45…）。
  - `runs/p89_vae_default_124f/`：`run.log`、`env_snapshot.txt`、`gate.log`、`mon.log`（28 RAW samples）、`host_mem.log`（32 samples）、`mon_summary.json`、`rc.txt`（0）、`wall.txt`（61.710145213）、`p89_run_console.out`（初始 gate 的 `GATE: FAIL` 字樣；見 §3.5）、`out/`（mp4 5,429,415 B、wav 662,444 B、5 previews、timings_vae.json）。**大檔 frames_uint8.npy（384 MB）留 B70 `/tmp/xuan-xpu-p89/runs/p89_vae_default_124f/out/`（唔入 git）。**
  - `README.md`。
- B70 保留：`/tmp/xuan-xpu-p89`（tree：p88 copy＋P89 default-ON flip；`p89_run_vae.sh`、`p89_guard.sh`、`p89_static_runner_check.py`、`p89_vae_defaults_on.diff`、`p82_mon_summ.py`、`p88_*` 原檔、`vendor_snapshot/`〔b30098d1…；`vae.py.p87.orig` 46834758…〕、`runs/p89_vae_default_124f/`、`runs/p82_default_res8/out/final_latents.pt`〔a211c114…〕、`p89_tmp/`、`p89_run_console.out`）；`/tmp/xuan-xpu-p88` 未改（a9289b8c…、b30098d1…、runs/p88_stream_mux_124f 產物）；`/tmp/xuan-xpu-p87`、`p85`、`p86`、`p84`、`p83`、`p82`、`p81`、`p75`… 保留未改。
- **未 commit**；工作樹新增：`xpu/phase89/patches/`、`samples/p89_vae_default/`、`XPU_PORT_PHASE89.md`；既有 `xpu/phase11/p11_run.py`（5e63083b…）未改；既 `xpu/phase87/patches/`、`xpu/phase88/patches/` 未改。

---

## 8. 合規 checklist

- [x] p89 tree 由 p88 copy；p88/p87/p85/p86/p84 tree 未改（guard 內重新驗 md5）；worktree 原檔未動（只加新檔）；bot-2/NIMNIM 原檔唯讀；未 commit；未傳私密資料。
- [x] default-ON flip：3 個 toggle unset default ON（`!= "0"`）；明確 `=0` 可關；`P11_VAE_TIMERS` 維持 default OFF；vendor hook 不變（b30098d1…；owner 原檔 46834758… 不變）；P87.1 綁定／fail-closed 4 literal 全部 byte-identical；冇 drift、冇 fuzz、冇手動 edit。
- [x] 靜態檢查：py_compile／AST／owner-venv import／GUARD PASS／STATIC-RUNNER-CHECK PASS（default-ON literals、toggle 語意、binding 次序、fail-closed、diff 5+7）；`torch.xpu.Event()` constructible；`intermediate_device()==cpu`。
- [x] 安全：單 process／queue／handle（before/after leftover 0）；timeout 900 s INT＋45 s grace（實際 61.710 s）；VRAM < 28 GiB（peak 6,296）；host RAM headroom（avail min 24,945 MiB）；單 xpu-smi 2 s sampler＋host MemAvailable 2 s sampler；before/after gate；**冇 retry**；**1 gated run total**；0 reset（0→0）、0 Oops、0 OOM、0 zombie、healthy 3→3、GPU idle 228 MiB owner healthy；0 事故。
- [x] 任何 kernel launch ≤98,304 WI／SLM≤131,072 B：**無新 kernel／無新 C++／無新 SYCL**（純 Python toggle 表達式；torch-xpu 內核為 torch 內建）。
- [x] 輸出 parity：mp4/wav/frames/5 previews 全部 byte-identical to anchors（**default 路徑**）；gold parity 不變。
- [x] 文件：`XPU_PORT_PHASE89.md`、`xpu/phase89/patches/`、`samples/p89_vae_default/`（含 README）。

---

*（本檔由 Phase 89 工作 session 撰寫；所有數字取自 B70 `/tmp/xuan-xpu-p89/runs/p89_vae_default_124f/` 的 run.log／timings_vae.json／gate.log／mon.log／host_mem.log／mon_summary.json／env_snapshot.txt／rc.txt／wall.txt 與 `samples/p89_vae_default/` 內的拷貝；Phase 83–88 數字引自 `XPU_PORT_PHASE8x.md` 與 `samples/` 內的對應檔。未 commit。）*
