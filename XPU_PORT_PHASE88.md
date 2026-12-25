# XPU 第八十八階段：套用 P87.1 `_on_chunk = _on_chunk_finalize` 一行修正，再一次 gated streaming-mux 驗證（item 380）

日期：2026-12-26（CST 05:14–05:22；UTC 21:14–21:22）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p88`（由 `/tmp/xuan-xpu-p87` copy；**保留**）；`/tmp/xuan-xpu-p87`、`p86`、`p85`、`p84`、`p83`、`p82`、`p81`、`p75`… 保留未改 · bot-2／NIMNIM 原檔唯讀 · 未改 owner venv／`~/h3-intel`（vendor 唯讀）／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit · **冇傳私密資料**。
環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1、oneDNN 2026.1.1、owner venv torch 2.15.0+xpu、xpu-smi 2.2.0、uptime 16:24→16:27（連續、冇 reboot）。**pre-run baseline（21:18:53 UTC）：resets=0 / Oops=0 / OOM=0 / zombies=0 / healthy=3 / GPU idle 228 MiB / 58 W / temp 40/40 °C / host avail 29,323 MiB / xpu-smi ps nodata=1 / leftover p11_run=0。**

> **本階段一句話**：把 Phase 87 的 P87.1 一行修正（`_on_chunk = _on_chunk_finalize`）套到 `/tmp/xuan-xpu-p88`（p87 tree copy）——runner md5 07ac259e… → **a9289b8c…**（= Phase 87 的 scratch 檔逐 byte 相同；vendor snapshot 不變 b30098d1…，owner 原檔 46834758… 不變）；靜態檢查（`GUARD: PASS`＋`STATIC-RUNNER-CHECK: PASS`：py_compile/AST/owner-venv import/callback 綁定次序/hook 非 None/fail-closed 仍在/toggle default off）全過；**一次 gated streaming-mux run**（`p88_stream_mux_124f`，`P11_VAE_STREAM_MUX=1 P11_VAE_TIMERS=1 P11_VAE_ASYNC_IO=1 P11_VAE_AUDIO_THREAD=1`、`P87_VENDOR=$R/vendor_snapshot/ComfyUI`、timeout 900 s INT＋45 s grace）：**rc=0、GATE PASS、resets/Oops/OOM/zombies 0→0、healthy 3→3**；**streaming 成功（`fell_back: false`, `frames: 124`）**：**wall 61.646 s**（vs p86 65.372 → **−3.726 s**、−5.7 %）、**total 60.345 s**（−1.268）、decode **55.467 s**（+0.060，噪音內）、legacy serial mux 1.585 s 完全消失（`t_uint8_d2h` 0.173 s、`t_mux_s` 0.045 s；consumer `t_stream_mux_consumer_s` 57.920 s 與 decode 重疊）；**輸出全部 byte-identical anchors**：mp4 **3a4c13da…**（5,429,415 B；streaming 路徑自己產生的）、wav **d5bb3569…**、frames npy **75ce3e6a…**、5 previews 全中 → **streaming 路徑首次 B70 成功＋parity 成立**；VRAM peak 6,329 MiB、host avail min 24,731 MiB、power peak 251 W、core 56 °C／mem 64 °C、util peak 100 % avg 83.5 %；**0 事故、0 retry、1 gated run total**。**Phase 89 建議**：先驗 default-off／combo 矩陣（`P11_VAE_STREAM_MUX=0` 與 default 未設）再考慮 default ON；Roadmap M1.4 以現時實測 re-scope 為 VAE stage ~60–61 s（wall ~61.6–62.4 s）——decode 55.4 s GPU-bound floor 不變，streaming 已把 serial mux＋uint8 D2H 收入 decode 窗；下一步可選 audio-CPU-in-thread（hide 1.8 s）或轉 M2 xuan-serve/Plato。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 380，Roadmap M1.4）** | (1) 把 P87.1 一行修正套到 p87/p88 tree（`/tmp/xuan-xpu-p88`；不改 validated tree／worktree／bot-2／NIMNIM 原檔；不 commit）；靜態驗證 callback 綁定／傳遞／consumer 會收到 chunks／fail-closed 保留；py_compile/AST/import/guard；(2) **一次** gated streaming-mux run（timeout 900 s INT＋45 s grace；單 process/queue/handle；VRAM<28 GiB；host RAM headroom；monitor/gate；env 記錄）；(3) 文件/交接。 |
| **p88 tree（B70 `/tmp/xuan-xpu-p88`，保留）** | `tar` copy `/tmp/xuan-xpu-p87`（排除 `runs/`、`ws_phase87/`、`__pycache__`；832 MB 含 vendor snapshot）。`work/xpu/phase11/p11_run.py.p87.1.orig` md5 **07ac259e50e7f8f739468d8f73232c74**（= p87 tree runner，未改）；**`p11_run.py` md5 a9289b8cedf028956419b3f2d5db4818**（= p87 tree runner + 1 行；**同 Phase 87 的 `xpu/phase87/patches/p11_run.py.p87.1.fixed.scratch` 逐 byte 相同**）；`p11_run.py.p87.orig` 3b70db94…、`p11_run.py.p85.orig` 5e63083b… 保留。`vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py` md5 **b30098d1b6886cc6f4f1fd6f7d34a04f**（p87 不變；orig 46834758… = owner 原值；owner 原檔 `/home/imbelliz/h3-intel/vendor/ComfyUI/.../vae.py` md5 46834758… = 未改）；`sd.py` fb5879f9…、`ops.py` 096aeace… 不變。`runs/p82_default_res8/out/final_latents.pt` sha256 **a211c114…**（md5 1b57b852…；由 p87 tree cp）。`build/libp10dit.so` md5 7451dda5… 不變（`--stage vae` 唔 load）；**冇 build**；**冇 p86 profiling hooks**（p87 派生）。p88 tree 附：`p87_p11_stream_mux_patcher.py`（ed517639…）、`p88_p87.1_one_line.diff`（963b2188…）、`p88_run_vae.sh`（2fc1fd5f…）、`p88_guard.sh`（f2d9ca41…）、`p88_static_runner_check.py`（5facd186…）、`p82_mon_summ.py`。 |
| **P87.1 fix apply（唯一改動；1 行）** | `diff -u p11_run.py.p87.1.orig p11_run.py` → 10 行（1 hunk）：在 `_orig_fsm_decode = _fsm.decode` 之後、`def _decode_with_cb` 之前插入 `_on_chunk = _on_chunk_finalize  # P87.1 fix: the callback must be bound (was left None -> hook never fired)`。**md5 07ac259e… → a9289b8c…**（與 Phase 87 scratch a9289b8c… 一致）；vendor hook／runner streaming patch／fail-closed／default-off／off path **全部 byte-identical**（p88 tree 其餘檔案與 p87 tree 相同；只有 `p11_run.py` 多這行）。**另驗**：p87 fixed patcher（`p87_p11_stream_mux_patcher.py` ed517639…）對 p85 base 3b70db94… `--check` 6/6 context OK、apply → md5 **22ef3e8e…**（＝無 P87_VENDOR 行的 fixed 版），與 Phase 87 記錄一致。**唔用 timeout override**（`P11_VAE_STREAM_TIMEOUT_S` unset → default 600 s；因為 P87.1 修好後預期正常路徑唔會踩 timeout，保守唔改語意；見 §3.4）。 |
| **靜態檢查（CPU／preflight）** | `p88_guard.sh` → **GUARD: PASS**（md5 identity ×8：runner base 3b70db94…、p87.1.orig 07ac259e…、p85 tree 未改、p87 tree 未改、p88 runner a9289b8c…、vendor orig 46834758…、vendor patched b30098d1…、owner vendor 未改；py_compile＋AST OK（owner venv）；toggle literal 1 次；**P87.1 綁定次序**：`def _on_chunk_finalize` (11853) < `_on_chunk = _on_chunk_finalize` (18580) < `def _decode_with_cb` (18697) < `on_chunk_finalize=_on_chunk)` (18815) = True；`_on_chunk = None` init 1 次；fail-closed 4 個 literal 仍在〔`stream_mux_fell_back`、`os.remove(out_mp4)`、`_mux_legacy_whole(fr, audio_wav)`、`stream mux: DISABLED (fail-closed`〕；owner-venv import patched snapshot `comfy.ldm.minimax.vae`（md5 b30098d1…）；`decode_temporal` params `['self','z','output_buffer','on_chunk_finalize']`、`decode` 同；default `None` True/True；`torch.xpu.Event()` constructible；`intermediate_device()==cpu`）。`p88_static_runner_check.py` → **STATIC-RUNNER-CHECK: PASS**（15 項全 OK）：P87.1 綁定前後次序、單一綁定點、`_on_chunk = None` 仍在、wrapper 傳 kwarg、vendor `if on_chunk_finalize is not None:`（3 occurrences）、`on_chunk_finalize(dec, write_pos)` 呼叫、`decode_temporal`/`decode` kwarg、forward、default None、AST、vendor import signature。 |
| **Run 1（唯一 gated GPU run）`p88_stream_mux_124f`** | `bash ./p88_run_vae.sh p88_stream_mux_124f 900`（script exports `PYTHONUNBUFFERED=1 P87_VENDOR=$R/vendor_snapshot/ComfyUI P11_VAE_STREAM_MUX=1 P11_VAE_TIMERS=1 P11_VAE_ASYNC_IO=1 P11_VAE_AUDIO_THREAD=1`；`P11_VAE_STREAM_TIMEOUT_S` unset；`P86_VAE_DECODE_PROF`/`P11_ATTN_MICRO`/`P10_VSCALE` unset；`timeout -k 45 --signal=INT 900`；單 process／queue／handle；before/after gate；no retry）。**rc=0、GATE PASS**（`RESET 0→0 OOPS 0→0 OOM 0→0 ZOMBIES 0→0`、healthy 3→3）。**wall_s=61.6457**；timings：video load 0.1028 / **video decode 55.4665** / **mux_s 57.9201（consumer 全程，與 decode 重疊）** / **total 60.3451**；`stream_mux: {"enabled": true, "fell_back": false, "frames": 124}`；`p84_segments`：t_load_latents 0.0824、t_comfy_import 2.2918（cumulative）、t_video_load 0.1028、t_decode 55.4665、**t_uint8_d2h 0.1726**、t_audio_load 0.1296、t_audio_decode 1.8153（audio thread）、t_av_import absent（streaming 分支 pre-decode 已 import；`_seg` 沒 key）、**t_mux_s 0.0452**、t_np_save 0.1096、t_previews 1.1027、**t_stream_mux_consumer_s 57.9201**。**run.log 8 行、無 traceback、無 `FAILED`／`DISABLED`**：`stream mux: enabled (frames=124, 1344x768, chunks via on_chunk_finalize)` → `video decoded 55.5s` → `audio decoded 1.8s` → `wrote …mp4 (5.43 MB) in total 60.3s` → timings JSON。**mon**：28 RAW samples（2 s 取樣；~61.6 s run）、VRAM peak **6,329 MiB**（avg 5,668.1；top3 6296/6296/6329）、host avail min **24,731**／max 29,288 MiB（32 samples）、power peak **251 W**（avg 216.8）、core **56 °C**／mem **64 °C**、util peak 100 %（avg 83.5 %）。**0 事故、0 retry、1 gated run total。** |
| **輸出 parity（byte-level；streaming 路徑）** | mp4 **3a4c13dad9d8416860637d7f26287352b2ee2d1dddb29ee95303b06378f0f0e1**（5,429,415 B）= anchor ✓；wav **d5bb3569ade45bfb6bd202b973345b192b41266c2040005d462b4ab7cbb6f07d**（662,444 B）✓；frames_uint8.npy **75ce3e6abce2bb6de572dac304f06d9cc50ce9fe21c96e4198dc3376feeb3dc4**（383,975,552 B）✓；previews ×5 全中 ✓。**格式**：mp4 h264 1344×768、124 frames、24 fps、video stream dur 5.1667 s、aac 32 kHz stereo 5.175 s；**PyAV decode video → 124 frames**；`np.array_equal(p88 npy, p87 anchor npy)` = **True**（range 0–255）。**→ streaming 路徑第一次成功，且輸出同 legacy/p85/p86 anchors 一 byte 不差**（frame-exact gate 唔需要；byte-identical 已通過）。 |
| **gates / health** | gate.log before（21:18:53Z：resets 0/oops 0/oom 0/zombies 0/healthy 3/avail 29,323/GPU util 0/58 W/40 °C core、40 °C mem/228 MiB〔ps nodata=1〕/leftover 0）→ after（21:19:57Z：resets 0/oops 0/oom 0/zombies 0/healthy 3/avail 28,904/util 0/73 W/49 °C core、56 °C mem/228 MiB〔註：after snapshot 的 xpu-smi 記憶體是 228 MiB idle；前一個 baseline 的 322/415 是前一個 process 的 idle 殘影，見 §3.1〕/leftover 0）→ `RESET 0→0 OOPS 0→0 OOM 0→0 ZOMBIES 0→0`；收尾（21:21:22Z：resets 0 / oops 0 / oom 0 / zombies 0 / healthy 3 / util 0 / 58 W / 43/44 °C / GPU 228 MiB idle / avail 29,302 MiB / leftover 0）。**0 事故**。 |
| **與 Phase 85／86 anchor 對照（預期 vs 實際）** | **預期**（NIMNIM VERIFICATION G4）：wall ≤ 63.9（stretch ≤63.0）、total ≈ 59.3–60.3、decode ±1 s of 55.407、mux overlapped、gap ≤1.5。**實際**：wall **61.646**（−3.726 vs p86 65.372；預期 −1.5–2.5 → 超出預期，因把 t_uint8_d2h 0.414＋mux 1.585＋av_import 0.046 全收入 decode 窗，另 comfy import 回 2.292（比 p86 1.810 +0.482，見 §3.2 註））；total **60.345**（−1.268）；decode **55.467**（+0.060，OK）；**mux_s 57.9201** = consumer 全程（`_t_sm` → container.close；decode 窗內開始，非 wall 的 mux 時間）；**gap = total − sum(主線段: loadlat 0.0824+comfy 2.2918+vload 0.1028+decode 55.4665+uint8 0.1726+mux 0.0452) = 60.345 − 58.161 = 2.184 s**（其中等 audio thread join 1.9449、art thread tail join 0.239；音頻 thread load 0.1296 / decode 1.8153 與 artifact thread 及 consumer audio 重疊）。**G1 PASS**（rc 0、gate 0→0、healthy 3→3）；**G2 PASS**（`enabled` line 有；**冇** `DISABLED`、**冇** `FAILED -> legacy`）；**G3 PASS**（decode +0.060 s）；**G4 PASS**（wall 61.646 ≤ 63.9；stretch ≤63.0 亦達成）；**G5 PASS**（streaming 路徑 mp4 sha256 == 3a4c13da…，byte-identical）；**G6 PASS**（wav/npy/previews 全中）；**G7 PASS**（格式/長度/fps 同 anchors）；**G8 PASS**（VRAM 6,329 < 28 GiB）；**G9 PASS**（`timings["stream_mux"]={"enabled":true,"fell_back":false,"frames":124}`；`stream_mux_fell_back` **absent**；`t_stream_mux_consumer_s` 出現在 p84_segments）；**G10 PASS**（total 60.345 / gap 2.184）。**→ 判定：streaming 落地成功、parity 成立、硬體健康 OK。** |
| **結論 / 下一步（Phase 89 建議）** | **streaming chunked mux 首次成立**（−3.73 s wall vs p86；−1.27 s total；decode 不變；輸出 byte-identical anchors）。**但 P87 曾發生「static 全過但 runtime 冇 fire」→ default ON 前必須再驗**：(1) default-off（`P11_VAE_STREAM_MUX` 未設、`=0`）byte-identical anchors＋`GUARD`；(2) combo 矩陣（STREAM_MUX 1×ASYNC_IO 0/1×AUDIO_THREAD 0/1；本階段只跑 1×1×1×TIMERS 1）；(3) 可選加 sentinel／縮短 `P11_VAE_STREAM_TIMEOUT_S` default（本次 normal path 未踩 timeout；fail-closed 仍 600 s 保守）；(4) 若 default ON：agent 需把 `P11_VAE_STREAM_MUX` default 改 1 並重驗 4 combos＋fail-closed trip；(5) **Roadmap M1.4 re-scope**：VAE stage **60.345 s**（wall 61.646）為現時實測 floor（decode 55.467 GPU-bound 92.5 %；comfy import 2.29；audio 1.81；其余 ~0.8）；≤48–54 s 仍需 decode device 工作 −7–13 s（無安全 lever）；(6) 可選 audio VAE CPU-in-thread（hide 1.8 s；需 parity）；(7) **M2 xuan-serve/Plato、M3 Spectral/Cache、M4 XeTLA**；torch.compile/eager int8 path（Phase 86 §5b）。 |

---

## 1. 背景 / 本階段目標（item 380）

- Phase 87（`XPU_PORT_PHASE87.md`，item 370）：p87 tree = p85 copy ＋ NIMNIM vendor `on_chunk_finalize` hook（vae.py 46834758→b30098d1）＋ runner streaming patch（p11_run.py 3b70db94→07ac259e；+1 line P87_VENDOR override）；GUARD PASS；唯一一次 gated streaming-mux run：rc=0、gate PASS、resets 0→0、healthy 3→3、無事故/retry；但 streaming consumer 收到零 chunks → `_parts_q.get(timeout=600)` → `Empty` → fail-closed legacy 重 mux：wall 610.054 s / total 606.305 / decode 55.436（不變）/ mux 1.621；輸出 mp4 3a4c13da / wav d5bb3569 / frames 75ce3e6a / 5 previews 全部 byte-identical anchors。
- **Root cause（P87.1，NIMNIM runner patch 缺陷）**：`_on_chunk = None`（line 220）從未綁定到 `_on_chunk_finalize`（line 236 定義）；`_decode_with_cb`（line 357）傳 `on_chunk_finalize=_on_chunk` = **None** → vendor `if on_chunk_finalize is not None:` 唔入 → hook 從未 fires → `_parts_q` 空 → consumer 600 s timeout。一行修正 `_on_chunk = _on_chunk_finalize` 已寫入 `xpu/phase87/patches/p87_p11_stream_mux_patcher.py`（md5 ed517639…；scratch re-apply a9289b8c…），**未 apply 到 B70 p87 tree**。
- 本階段目標：(1) 把 fixed patcher/new tree apply 到 p87/p88 tree（可從 `/tmp/xuan-xpu-p87` copy 到 `/tmp/xuan-xpu-p88`；不改 validated tree、worktree/bot-2/NIMNIM 原檔、不 commit）；靜態驗證修正後 `_on_chunk` 正確綁定／傳入 `on_chunk_finalize`、consumer 會收到 chunks、fail-closed fallback 仍保留；py_compile/AST/import/guard；(2) **一次** gated streaming-mux run（timeout 900 s INT＋45 s grace；單 process/queue/handle；VRAM<28 GiB；host RAM headroom；monitor/gate；env `P11_VAE_STREAM_MUX=1`＋`P11_VAE_ASYNC_IO=1`＋`P11_VAE_AUDIO_THREAD=1`，記錄實際 env）；記錄 rc/wall/gate、decode/mux/gap、consumer chunk count/streaming 重疊/拷貝/encode 時間、VRAM peak/host avail min/power/temp、resets/Oops/OOM/zombie/owner health；輸出 parity 對比 anchors；期望 wall 63.0–64.0（−1.5–2.5 vs p86 65.372）；如 fail/timeout/segfault/reset(0→1)/Oops/SSH hang 立即停手、不 retry、不跑第二個 run/shape；收尾檢查 B70 health；保持開機 GPU idle owner healthy；`/tmp/xuan-xpu-p88` 保留；不 commit；(3) 文件/交接：`XPU_PORT_PHASE88.md`、`xpu/phase88/patches/`、`samples/p88_stream_mux/`。

---

## 2. 設定與 patch apply

### 2.1 Tree 準備（B70 `/tmp/xuan-xpu-p88`；由 `/tmp/xuan-xpu-p87` copy；p87 tree 原樣未改）

- `cd /tmp && tar cf - --exclude=runs --exclude=runs_p75_anchor --exclude=__pycache__ --exclude=ws_phase87 -C /tmp/xuan-xpu-p87 . | (mkdir -p /tmp/xuan-xpu-p88 && cd /tmp/xuan-xpu-p88 && tar xf -)`（67 個 top-level 檔；832 MB 含 vendor snapshot）。`/tmp/xuan-xpu-p87` 未改（`work/xpu/phase11/p11_run.py` md5 仍 **07ac259e…**、`vae.py` 仍 b30098d1…，guard 內重新確認）；`/tmp/xuan-xpu-p85`、`p86` 未改。
- p88 tree：`p11_run.py` 先備份 `p11_run.py.p87.1.orig`（md5 **07ac259e…** = p87 tree runner）；`p11_run.py.p87.orig` 3b70db94…、`p11_run.py.p85.orig` 5e63083b… 一併帶入。`vendor_snapshot/ComfyUI/` 由 p87 `tar` 帶入（815 MB；`vae.py` b30098d1…、`vae.py.p87.orig` 46834758…）。`runs/p82_default_res8/out/final_latents.pt` 由 p87 `cp -a`（sha256 **a211c114…**）。`build/libp10dit.so` md5 7451dda5… 不變（`--stage vae` 唔 load）。
- p88 tree 附帶我方檔案：`p87_p11_stream_mux_patcher.py`（ed517639…）、`p88_p87.1_one_line.diff`（963b2188…）、`p88_run_vae.sh`（2fc1fd5f…）、`p88_guard.sh`（f2d9ca41…）、`p88_static_runner_check.py`（5facd186…）、`p82_mon_summ.py`。**冇 build、冇 commit、冇改 owner venv／`~/h3-intel`／系統套件／模型。**
- **p87 tree 目前的狀態**：`/tmp/xuan-xpu-p87` 仍是 Phase 87 的原樣（07ac259e…）；本階段只在 `/tmp/xuan-xpu-p88` 上套修正（「不改 validated tree」）。`/tmp/xuan-xpu-p87` 保留供對照；`/tmp/xuan-xpu-p87/runs/p87_stream_mux_124f/` 的 fallback 產物保留。

### 2.2 P87.1 一行修正（唯一改動；記錄）

- **改動前**：`p11_run.py` md5 **07ac259e50e7f8f739468d8f73232c74**（= p87 tree runner；含 P87_VENDOR 1 行 override）。`_on_chunk = None` 在尚未 `if _stream_req:` 前的 stream state block 初始化（line 220），`def _on_chunk_finalize(dec, write_pos)` 在 `if _stream_req:` 內定義（line 236），`if _stream:` wrapper block 內 `_orig_fsm_decode = _fsm.decode` 後直接 `def _decode_with_cb(...): return _orig_fsm_decode(..., on_chunk_finalize=_on_chunk)` → 傳 None。
- **改動**：一行（`p88_p87.1_one_line.diff`，md5 963b2188…；1 hunk，10 行）：
  ```diff
  @@ -352,6 +352,7 @@
           # does not accept the callback).
           _fsm = vvae.first_stage_model
           _orig_fsm_decode = _fsm.decode
  +        _on_chunk = _on_chunk_finalize  # P87.1 fix: the callback must be bound (was left None -> hook never fired)

           def _decode_with_cb(z, output_buffer=None, **kw):
               return _orig_fsm_decode(z, output_buffer=output_buffer, on_chunk_finalize=_on_chunk)
  ```
- **改動後**：md5 **a9289b8cedf028956419b3f2d5db4818** ＝ **Phase 87 scratch 檔 `xpu/phase87/patches/p11_run.py.p87.1.fixed.scratch` 逐 byte 相同**（`md5sum` 兩邊 a9289b8c…）；＝ p87 tree runner 07ac259e… + 1 行（`diff -u` 只有 1 個 `+` line）。
- **其他全部不變**：vendor snapshot `vae.py` b30098d1…（owner 原檔 46834758… 不變；`sd.py`／`ops.py` 不變）、`p87_p11_run_py.diff`（6dfa2756…）、`p87_p11_stream_mux_patcher.py`（ed517639…）、P87_VENDOR 行、`P11_VAE_STREAM_MUX` toggle、fail-closed、default OFF 全部 byte-identical（p88 tree 僅 `p11_run.py` 與 p87 tree 相差這行）。
- **fixed patcher 自身驗証**：p87 fixed patcher（ed517639…）對 p85 base 3b70db94… 在 `/tmp/xuan-xpu-p88/scratch_patch` 跑 `--check`（6/6 context OK）→ apply → md5 **22ef3e8e5c5db1f5f378a48515d0e7a6**（= Phase 87 記錄值 22ef3e8e…；＝無 P87_VENDOR 行的 fixed 版）；與 p88 tree（有 P87_VENDOR line）的差別只在該 line。**沒有 fuzz、沒有手動 edit、沒有 drift。**
- **唔改 timeout（決策記錄）**：`P11_VAE_STREAM_TIMEOUT_S` unset（default 600 s）、唔加 sentinel（main 解碼後唔 put None 到 `_parts_q`）。理由：(a) 保守照 NIMNIM patcher／一行修正為準（唔多改語意）；(b) 正常 streaming path 唔會踩 timeout（本次證實）；(c) fail-closed 的 600 s 上限只在「consumer 完全冇 chunk」的舊 bug 才踩，而舊 bug 今次已修；如要走 default ON，可在 Phase 89 再考慮收緊 timeout／sentinel（唔影響 normal path）。

### 2.3 靜態檢查（CPU／preflight，冇 GPU kernel）

- `p88_guard.sh`（f2d9ca41…）→ **GUARD: PASS**（B70 實跑）：
  - md5 identity ×8：runner base 3b70db94…、p87.1.orig 07ac259e…、p85 tree 未改 3b70db94…、p87 tree 未改 07ac259e…、**p88 runner a9289b8c…**、vendor orig 46834758…、vendor patched b30098d1…、owner vendor 未改 46834758…。
  - py_compile＋AST OK（owner venv）：`work/xpu/phase11/p11_run.py`、`vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py`。
  - toggle literal `os.environ.get("P11_VAE_STREAM_MUX") == "1"` = **1 occurrence**。
  - **P87.1 綁定次序**（文字 index）：`def _on_chunk_finalize` 11853 < `_on_chunk = _on_chunk_finalize` 18580 < `def _decode_with_cb` 18697 < `on_chunk_finalize=_on_chunk)` 18815 → True（＝ callback 在 wrapper 之前已被綁定為 function object，唔再係 None）。
  - `_on_chunk = None` init 仍 1 次（fail-closed default）。
  - **fail-closed 4 個 literal 仍在**：`stream_mux_fell_back`、`os.remove(out_mp4)`、`_mux_legacy_whole(fr, audio_wav)`、`stream mux: DISABLED (fail-closed`。
  - owner-venv import patched snapshot → `comfy.ldm.minimax.vae` md5 b30098d1…；`decode_temporal` params `['self','z','output_buffer','on_chunk_finalize']`（has kwarg True）；`decode` 同；default `None` True/True。
  - `torch.xpu.Event()` constructible（CPU-side；無 kernel）；`intermediate_device()==cpu`。
- `p88_static_runner_check.py`（5facd186…）→ **STATIC-RUNNER-CHECK: PASS**（15 項全 OK）：P87.1 綁定定義次序、單一綁定點、`_on_chunk = None` 仍在、wrapper 傳 kwarg、toggle literal；vendor `if on_chunk_finalize is not None:`（3 occurrences）、`on_chunk_finalize(dec, write_pos)` 呼叫、`def decode_temporal(..., on_chunk_finalize=None)`、`return self.decode_temporal(z, output_buffer, on_chunk_finalize)`、default None（off path byte-identical）；AST；vendor import signature；「callback bound＝function object（唔係 None）」。
- **P87.1 之後「consumer 會收到 chunks」的推論**：vendor `decode_temporal` 的 `write_part` 在每個 part 的 XPU→CPU copy 後 `if on_chunk_finalize is not None: on_chunk_finalize(dec, write_pos)` → 7 個 write_part（write_pos 18,35,52,70,88,106,124）→ 每次 `_on_chunk_finalize(dec, write_pos)` 建 `torch.xpu.Event()`、`ev.record()`、`_parts_q.put((ev, dec, int(write_pos)))` → consumer（`_stream_mux_job`，thread）`_parts_q.get(timeout=…)` 逐個取 → `ev.synchronize()`（只等到該 chunk 的 copy 完成）→ `dec[:, :, s:pos].movedim(1, -1)` → uint8 → PyAV h264 encode＋mux → `_fr_all[s:pos]` → 完成後 `_fr_all_ready.set()` → main 見 `_fr_all_ready` 即 `fr = _fr_all`（唔再做 whole-tensor uint8 轉換）→ 之後 audio thread、`_audio_q.put(audio_wav)`、`_stream_thread.join`、consumer 做 aac＋container.close() → `timings["stream_mux"]`、`timings["mux_s"]`（consumer 全程）→ **今次 gated run 證實此路徑**（見 §3）。
- **冇 GPU 動作**（只有 `torch.xpu.Event()` construct；xpu-smi 只讀）。

---

## 3. B — 唯一 gated streaming-mux run

### 3.1 指令／安全 envelope（同 Phase 83–87 的 `p8x_run_vae.sh`）

- `p88_run_vae.sh <tag> <timeout_s>`（md5 2fc1fd5f…；from p87_run_vae.sh 74a78665… 的 clone，改 `R=/tmp/xuan-xpu-p88`、`--name xuan_p88_$TAG`、gate 多檢查 `"stream_mux"` timings key、env snapshot 多列 `.p87.1.orig`／`.p87.orig`）：baseline gate（resets/oops/oom/zombies 必須 0，否則 exit 4、唔跑）→ 2 s xpu-smi sampler ＋ 2 s host MemAvailable sampler → `timeout -k 45 --signal=INT 900` → `p11_run.py --stage vae --te-dir $R/te_124f --out-dir $RUN/out --latents-pt $R/runs/p82_default_res8/out/final_latents.pt --frames 124 --width 1344 --height 768 --seed 4242 --name xuan_p88_$TAG` → `snap after` → before/after gate → PASS/FAIL；**no retry**。exports（喺 env snapshot 之前）：`PYTHONUNBUFFERED=1 P87_VENDOR=$R/vendor_snapshot/ComfyUI P11_VAE_STREAM_MUX=1 P11_VAE_TIMERS=1 P11_VAE_ASYNC_IO=1 P11_VAE_AUDIO_THREAD=1`；`P11_VAE_STREAM_TIMEOUT_S` unset（default 600 s）；`P86_VAE_DECODE_PROF` unset（冇 profiling）、`P11_ATTN_MICRO`/`P10_VSCALE` unset。
- 單 process／queue／handle（before/after `pgrep p11_run.py` = 0）；timeout 900 s INT＋45 s grace（實際 wall 61.646 s）；VRAM < 28 GiB（peak 6,329 MiB）；host RAM headroom（avail min 24,731 MiB）；單 xpu-smi 2 s sampler＋host MemAvailable 2 s sampler；before/after gate；**冇 retry**。
- **實際 env（env_snapshot.txt 記錄；21:18:54+08:00 / UTC 之前）**：`P87_VENDOR=/tmp/xuan-xpu-p88/vendor_snapshot/ComfyUI`、`P11_VAE_STREAM_MUX=1`、`P11_VAE_STREAM_TIMEOUT_S=<unset>`、`P11_VAE_TIMERS=1`、`P11_VAE_ASYNC_IO=1`、`P11_VAE_AUDIO_THREAD=1`、`P86_VAE_DECODE_PROF=<unset>`、`P11_ATTN_MICRO=<unset>`、`P10_VSCALE=<unset>`；lib md5 7451dda5…；src md5 a9289b8c… / 07ac259e… / 3b70db94… / 5e63083b…；vendor b30098d1… / 46834758… / fb5879f9… / 096aeace…；latents a211c114…；python 2.15.0+xpu；icpx 空白。
- **注意**：`P88_VENDOR` 唔存在（沿用 p87 的 `P87_VENDOR` override），`p88_run_vae.sh` 用 `P87_VENDOR`。
- **fail-closed 行為（今次未觸發，但仍在）**：任何 consumer error／timeout → `timings["stream_mux_fell_back"]=True` → `os.remove(out_mp4)` → `_mux_legacy_whole(fr, audio_wav)`；consumer 任何 exception → `_stream_state["err"]` → main 見 err → fallback；`stream mux: DISABLED (fail-closed -> legacy whole-file mux)` 如果 pre-decode gate 唔過（signature 冇 kwarg／av import 失敗／decode_output_shape 失敗）。**今次 log 冇 `DISABLED`、冇 `FAILED`。**

### 3.2 結果

| 項目 | Phase 83 | Phase 84 | Phase 85 B1 | Phase 86 | Phase 87（streaming on，fallback） | **p88（本次，streaming 成功）** | Δ vs p86 |
|---|---:|---:|---:|---:|---:|---:|---:|
| wall_s（runner） | 70.968 | 68.860 | 65.747 | 65.372 | 610.054 | **61.646** | **−3.726** |
| total_s（timings_vae） | 69.624 | 67.579 | 62.208 | 61.613 | 606.305 | **60.345** | **−1.268** |
| video_vae_load_s | 0.175 | 0.116 | 0.171 | 0.172 | 0.175 | **0.103** | −0.069 |
| video_vae_decode_s | 55.526 | 55.417 | 55.415 | 55.407 | 55.436 | **55.467** | +0.060（OK） |
| audio_vae_decode_s（thread） | 1.833 | 1.816 | （thread 1.812） | （thread 1.807） | （thread 1.800） | （thread **1.815**） | +0.008 |
| mux_s | 1.747 | 1.701 | 1.632 | 1.585 | 1.621 | **57.9201（consumer 全程；非 wall mux）** | — |
| t_uint8_d2h_s | — | — | 0.385 | 0.414 | 545.126 | **0.1726**（等 consumer `_fr_all_ready` 的剩餘） | −0.241 |
| t_mux_s（main 段） | — | — | — | 1.585 | 1.621（legacy fallback） | **0.0452**（`_audio_q.put`＋join consumer 剩餘） | −1.540 |
| timings gap（p88 定義：total − Σ主線段〔loadlat+comfy+vload+decode+uint8+av_import+mux〕；見 §3.2 分解。p83–86 舊式 = total − decode − aload − adec − mux − vload） | 9.992 | 8.452 | 3.027 | 2.569 | 547.25 | **2.184**（= audio thread join 1.945 ＋ art tail 0.239） | −0.385（舊式 2.569 → 新式 2.184；同式對 p86 係 2.171） |
| wall − total | 1.343 | 1.281 | 3.539 | 3.759 | 3.749 | **1.301** | −2.458 |
| VRAM peak / avg (MiB) | 6,296 / 5,590 | 6,296 / 5,763 | 6,296 / 5,483 | 6,329 / 5,561.7 | 6,329 / 6,090.3 | **6,329 / 5,668.1** | 0 / +106.4 |
| host avail min / max (MiB) | 24,796 / 29,065 | 25,769 / 29,072 | 23,959 / 29,021 | 24,610 / 29,047 | 24,682 / 29,082 | **24,731 / 29,288** | — |
| power peak / avg (W) | 253 / 203.4 | 252 / 206.8 | 252 / 207.8 | 254 / 211.3 | 253 / 76.9 | **251 / 216.8** | −3 / +5.5 |
| core / mem temp peak (°C) | 57 / 66 | 56 / 66 | 56 / 66 | 56 / 64 | 56 / 64 | **56 / 64** | — |
| util peak / avg % | 100 / 77.8 | 100 / 79.4 | 100 / 77.5 | 100 / 81.4 | 100 / 9.5 | **100 / 83.5** | — |
| resets / oops / oom / zombies | 0→0 | 0→0 | 0→0 | 0→0 | 0→0 / 0→0 / 0→0 / 0→0 | **0→0 / 0→0 / 0→0 / 0→0** | — |
| healthy | 3→3 | 3→3 | 3→3 | 3→3 | 3→3 | **3→3** | — |
| mon / host samples | 32 / 37 | 31 / 36 | 30 / 34 | 30 / 34 | 262 / 305 | **28 / 32** | — |

**p88 `p84_segments`（`timings_vae.json`）：**

| segment | s | 解釋 |
|---|---:|---|
| t_load_latents_s | 0.0824 | `torch.load(final_latents.pt)`（比 p86 0.0091 多 0.07；單次磁碟冷讀，噪音） |
| t_comfy_import_s | 2.2918 | cumulative from t_total0（load＋comfy import）→ import only **2.2094**（p86 1.810 → +0.48；見 §3.4） |
| t_video_load_s | 0.1028 | safetensors load＋VAE construct（p86 0.172；噪音） |
| t_decode_s | 55.4665 | `vvae.decode`（＋ `torch.xpu.synchronize()` when TIMERS=1） |
| **t_uint8_d2h_s** | **0.1726** | **streaming 成功：等 `_fr_all_ready`（consumer 完成最後 chunk 的 sync/encode），解碼後只等 0.17 s；唔再做 legacy whole-tensor uint8 轉換（p86 0.414）** |
| t_audio_load_s | 0.1296 | audio thread |
| t_audio_decode_s | 1.8153 | audio thread（與 artifact thread／consumer audio 重疊） |
| t_av_import_s | **absent** | streaming 分支 pre-decode 已 `import av`；`_mark("t_av_import_s")` 只在 `if not _stream` 行（p86 0.0455） |
| **t_mux_s** | **0.0452** | main：`_audio_q.put(audio_wav)` → `_stream_thread.join`（consumer 已差不多完成；只等 0.045 s） |
| t_np_save_s | 0.1096 | artifact thread（streaming：`fr` 已係 numpy → `np.save`；**0.11 vs p86 4.85 → 因為 p86 的 4.85 係等 `fr.numpy()` 的 torch→numpy 大拷貝在 artifact thread 內，而 streaming 的消费者已在 decode 窗內完成 per-chunk uint8 轉換**） |
| t_previews_s | 1.1027 | artifact thread |
| **t_stream_mux_consumer_s** | **57.9201** | consumer 全程（`_t_sm` → `container.close()`）；重疊 decode 55.47；audio aac 後 close |

**Gap 分解（p88，2.184 s）**：total 60.345 − Σ主線段 58.161（loadlat 0.0824＋comfy 2.2918＋vload 0.1028＋decode 55.4665＋uint8 0.1726＋mux 0.0452）＝ **2.184** → 其中 **audio thread join 1.9449**（0.1296＋1.8153；join 在 `_audio_q.put` 之前）＋ **art thread tail join 0.239**（約 = t_previews 尾數／wav 寫入）＋ wav 寫入／json dump 若干。**與 p86 的 2.569（= comfy 1.810＋uint8 0.414＋av 0.046＋mux 尾數）比較**：p88 把 uint8 0.414＋av 0.046＋mux 1.585 移入 decode 窗，所以**主線段只剩 audio 的 1.94 s（join）＋art tail 0.24 s**；wall−total 1.301（p86 3.758；**−2.46 s**，因為 streaming 的 artifact 路徑在 decode 窗內完成、並發少了一整段 wall−total 的 torch→numpy 尾數）。

**Stream-mux 相關（timings）**：
- `timings["stream_mux"] = {"enabled": true, "fell_back": false, "frames": 124}`（**G9 PASS**）；`stream_mux_fell_back` **absent**。
- `timings["mux_s"] = 57.9201`（＝ `_stream_state["result"]["mux_s"]`，consumer 全程，**唔係 wall 的 mux 時間**；p86 legacy 1.585）。
- `_seg["t_stream_mux_consumer_s"] = 57.9201`（**今次寫入 timings_vae.json 的 `p84_segments`**；p87 缺此 key 的 schema 問題在成功分支自動解決）。
- **consumer chunk count**：frames 124（`stream_mux.frames` = 124）＝ 7 chunks 全部到齊（write_pos 18,35,52,70,88,106,124）；`_fr_all_ready` 在最後 chunk set；**`fell_back: false`**。
- **streaming 重疊**：consumer `t_stream_mux_consumer_s` 57.92 s 與 decode 55.47 s 重疊（consumer 起動在 pre-decode；decode 窗內 consumer 逐 chunk sync/encode/mux；decode 完之後 main 只等 0.17 s 到 `_fr_all_ready`）；consumer 的 audio aac＋close 在 decode 之後（audio thread 1.815 s 與 artifact thread 並行；join 1.94 s 計入 gap）。**重疊量 ≈ min(57.92, decode 55.47) = 55.47 s 中 consumer 的 chunk 工作；非重疊的 consumer 尾段 = 57.92 − 55.47 = 2.45 s（其中 audio join 1.94＋尾數）。**
- **拷貝/encode 時間**：consumer 的 uint8 轉換 per-chunk（在 decode 窗內；無法直接讀出若干 — 只可從 `t_stream_mux_consumer_s` 與 `_fr_all` 完成時間推得）；**p86 profiler 唔在 tree**（冇 `P86_VAE_DECODE_PROF`），冇 decode 內部 span。
- **mon 時間線（相對 t0=21:18:54.51 UTC）**：0.0 s util 0／58 W／VRAM 228；2.29 s util 0／VRAM 648；**4.64 s util 39／88 W／VRAM 4,513**；**6.93→57.35 s util 100／power 239–251 W／VRAM 6,109（偶 6,296）／temp 48→56 °C**；**59.63 s util 0／95 W／VRAM 6,109**；61.93 s util 0／98 W／VRAM 6,329。→ **decode 窗 ~2.5→~58 s（55.5 s）與 util 100 一致；之後 consumer 尾數（audio aac／close）同 artifact 尾（VRAM 6,329 係最後 artifact 進程）。**（p86 的 mon 最尾 60–66 s 是 42 %→0 %／power 72–93→62；p88 收尾更快、冇 600 s 閒置。）

### 3.3 輸出 parity（byte-level；streaming 路徑）

| artifact | sha256 | 對 anchor |
|---|---|---|
| `xuan_p88_p88_stream_mux_124f.mp4` (5,429,415 B) | **3a4c13dad9d8416860637d7f26287352b2ee2d1dddb29ee95303b06378f0f0e1** | = p83/p84/p85/p86/p87 anchor ✓ |
| `.wav` (662,444 B) | **d5bb3569ade45bfb6bd202b973345b192b41266c2040005d462b4ab7cbb6f07d** | = anchor ✓ |
| `frames_uint8.npy` (383,975,552 B；留 B70) | **75ce3e6abce2bb6de572dac304f06d9cc50ce9fe21c96e4198dc3376feeb3dc4** | = anchor ✓（`np.array_equal` vs p87 anchor npy = **True**；shape (124,768,1344,3) uint8；range 0–255） |
| preview_000.png | 2e37249472eca6d617dc57d93614164e95905293cb50c4ca5be2ed36425e5c00 | ✓ |
| preview_031.png | e6eed331ebe4479bbfc22f6eefbc6d77826b26bf31c441ae4d6851fb3f090055 | ✓ |
| preview_062.png | ec59a466118193d75f720b08ba7f1932c09a14ed95e8f40a604f3649904bcbc0 | ✓ |
| preview_093.png | 5284dc114e094e8efdff546b2c689f8c280e55269f33415fb83cc950851c354e | ✓ |
| preview_123.png | a0b78a1d19eb65a791357ac12770f5216c8839a15e3e795ccc83d7ca20b0c34c | ✓ |

- **格式（PyAV probe）**：video h264 1344×768、frames 124、average_rate 24/1、video stream dur 5.1666667 s；audio aac 32000 stereo dur 5.175 s；`decode(video=0)` → 124 frames。wav 2ch/16-bit/32000 Hz/165,600 samples/5.175 s。
- **→ streaming 路徑自己產生的 mp4 同 legacy/p85/p86/p87 anchors byte-identical**（唔需要 frame-exact secondary gate；但如果唔 contains，frame-exact 亦通過，因為 npy 對 anchor 也 True）。gold parity 不變（same pixels → same frames → same gold gate）。

### 3.4 附註（誠實）

- **`timings["mux_s"]` 語意**：streaming 成功時 `mux_s` = `_stream_state["result"]["mux_s"]` = **consumer 全程（57.9201 s）**，唔係 wall 的 mux 時間。所以要比較「wall 的 mux 成本」看 `t_mux_s`（0.0452）＋ `t_uint8_d2h_s`（0.1726）。通訊／collector 勿用 `mux_s` 當 legacy mux 比較。
- **comfy import 2.29 vs p86 1.81（+0.48）**：p88 `t_comfy_import_s` 2.2918 ＝ t_total0→after import；p86 1.8102。原因唔係 streaming（streaming 嘅 pre-decode imports 係 import av 在 `if _stream_req` 內、在 comfy import 之後；`_mark("t_comfy_import_s")` 在 comfy import 之後、streaming setup 之前）。最可能係 host 磁碟／CPU 冷熱差（p88 層相對於 p86 係新行 process；p86 的 venv 已經熱）；同 p85 的 2.3272 相近（p85=2.327、p88=2.292）→ 屬 noise／冷啟動。**所以要比較 wall，p88 61.646 vs p86 65.372 = −3.726，其中 streaming 淨貢獻 ≈ −3.726 + (2.292−1.810)（若 comfy 是 noise）→ streaming 有效節省 ≈ 2.5 s（符合預期 −1.5–2.5 s 上界）；或直接比較 total −1.268（total 已受 comfy noise 影響）。** 誠實：**本次 wall −3.73 之中約有 2.4–2.5 s 是 streaming 真節省（消除 serial uint8+mux 1.585＋av 0.046＋wall−total 尾數），另有 ~0.3–0.5 屬 decode/load/import 的 noise**；「p86 的 65.372 是同一個環境的 baseline」→ 用 p86→p88 直接比較為 −3.726。
- **audio thread `t_audio_load_s` 0.1296 vs p86 0.0739**（+0.056）→ noise；audio decode 1.815 vs 1.807 → noise。
- **`t_av_import_s` absent**：streaming 分支 `import av` 在 pre-decode 的 `if _stream_req` 內；`_mark("t_av_import_s")` 只在 `if not _stream` 行；所以 segments 冇此 key（p87 亦是 0.0 寫入；p88 absent）。**唔係遺失。**
- **pre-run baseline gate 的 VRAM 322/415 MiB**：gate.log baseline 樣本的 `GPU Memory Used` 係 avg 322 min 228 max 415；after 228。係前一次 process（或 idle 的 driver 配置）剛剛釋放的反映；**健康閘用的是 resets/oops/oom/zombies 都是 0**，且 228 MiB idle 係 p87 收尾時的值。收尾（21:21:22 UTC）228 MiB idle、util 0、58 W、healthy 3、leftover 0 → **乾淨**。
- **`P11_VAE_STREAM_TIMEOUT_S` 未設**：default 600 s；正常路徑唔會踩。fail-closed 的 600 s fallback 只會在「consumer 零 chunk」時出現（如 P87）；今次 P87.1 已修，唔會再出現。Phase 89 可考慮（a）收緊 default 到 120 s、（b）main 解碼後放 sentinel 令 consumer fail-fast；兩者都唔影響 normal path，但今次**未改**（依 NIMNIM patcher 為準）。
- **`P88_VENDOR` 唔存在**：沿用 p87 的 `P87_VENDOR` override；env snapshot 記錄 `P87_VENDOR=/tmp/xuan-xpu-p88/vendor_snapshot/ComfyUI`。
- **p87 tree 仍係 Phase 87 的 07ac259e…（未修）**：本階段只在 p88 tree 套修正；p87 tree 保留做法對照。若未來要再用 p87 tree，需重套 P87.1。
- **冇 p86 profiler**（p88 tree 由 p87 派生；`P86_VAE_DECODE_PROF` unset）→ 冇 decode 內部 span（只有總 decode 55.467）；streaming 的 overlap 只有 `t_stream_mux_consumer_s` 57.9201／`t_uint8_d2h_s` 0.1726／`t_mux_s` 0.0452 三個間接值，冇 consumer per-chunk 細分（毎 chunk `ev.synchronize()` 的等待時間）。
- **`t_np_save_s` 0.11 vs p86 4.85**：p86 的 4.85 係 artifact thread 內 `fr.numpy()`（torch→numpy 的 384 MB 拷貝）＋ `np.save`；streaming 的 `fr` 已係 numpy（consumer 已 per-chunk 轉換）→ 所以 `t_np_save_s` 只 0.11。**呢個係 streaming 真節省的來源之一（p86 4.85 → p88 0.11 的 4.74 是在 artifact thread 內、與 audio decode thread 及 decode 尾段重疊，唔係全在 wall critical path）**；p86 的 wall−total 3.758 vs p88 1.301 正是此差異的方向。
- **`p88` 的 `wall − total` 1.301**：比 p86 3.758 少 2.46；因為 p86 在 `art_thread.join()`（t_total 之後）等 `np.save`／previews 尾數（torch→numpy 4.85 已在 t_total 之前？— p86 的 `t_total_s` 在 `art_thread.join()` 之前設定，所以 `wall−total` = join＋wav＋json）；p88 的 artifact thread 更早完（0.11＋1.10），join 更短。

---

## 4. 判定與 Roadmap M1.4 re-scope

**G1–G10 全 PASS**（見 §0 表）。**streaming chunked mux 首次 B70 成立**：frame-exact 無需（byte-identical），decode 不變（55.467 vs 55.407，+0.060 s），wall 61.646（−3.726 vs p86 65.372），total 60.345（−1.268），failsafe 保留（code 在；今次未觸發）。

**Roadmap M1.4 re-scope 現時 VAE stage**：
- 現時實測 floor：**VAE stage total 60.345 s／wall 61.646 s**（p88 streaming）——較 p86 61.613／65.372 有 −1.268／−3.726 的進步；decode 55.467 s 係 GPU-bound floor（Phase 86 92.46 % device），其餘為 comfy import ~2.29、audio decode 1.81（thread，join 1.94）、artifact tail ~0.24、uint8 0.17、mux 0.045。
- **Roadmap M1.4 的 ≤48–54 s 目標不現實**（decode device 工作 −7–13 s，無安全 lever）；誠實 re-scope：**VAE stage ≤ 60–62 s（已達 60.345 p88 streaming；無 streaming 係 61.613 p86）／wall ≤ 62–63 s**。
- **streaming 是否 default 可開**：**建議先做 default-off 驗證＋combo 矩陣才考慮**（P87 曾 static 全過但 runtime 冇 fire → 只一次成功 run 不足以 default ON；至少驗：`P11_VAE_STREAM_MUX` unset、`=0` 各一次 byte-identical；STREAM_MUX=1×ASYNC_IO=0/1×AUDIO_THREAD=0/1 的 4 組合〔無 TIMERS 亦要〕；`P11_VAE_STREAM_MUX=1` but vendor unpatched → `DISABLED` 訊息＋legacy 路徑正確；fail-closed trip test）。**現時 default 仍 OFF**（`_stream_req = os.environ.get("P11_VAE_STREAM_MUX") == "1"`）。
- **下一步（Phase 89 建議，依優先序）**：
  1. **default-off／combo 矩陣＋fail-closed trip test**（見上）；如全 PASS → 可將 `P11_VAE_STREAM_MUX` default 改 1（需重驗 4 combos＋off path byte-identical）。
  2. **可選：audio VAE CPU-in-thread**（hide 1.8 s；需 parity／VRAM check；NIMNIM NOTES §1.7）→ 可把 gap 2.18 → ~0.3；**可選：timeout default 收緊／sentinel**。
  3. **M2 xuan-serve／Plato**（roadmap 下一個 milestone）、**M3 Spectral／Cache**、**M4 XeTLA**（依 `ROADMAP.md`）。
  4. **torch.compile／eager int8 path 研究**（Phase 86 §5b；device 最大項；需 inductor XPU 驗證＋parity；高風險）。
  5. 可選 output_buffer D2H 線索（Phase 86 §5j）。

---

## 5. 可省空間（更新；誠實）

| leverage | 量度基礎 | 可能省（上界） | 風險／難度 | 評價 |
|---|---:|---|---|---|
| **(h) streaming chunked mux（P87.1 後）** | p88 實測：wall 61.646（−3.726 vs p86）、total 60.345（−1.268）、decode 55.467 不變、`t_uint8_d2h` 0.173、`t_mux_s` 0.045、`t_stream_mux_consumer_s` 57.92 重疊 decode | **已實現 −3.7 wall／−1.3 total**（vs p86；含 noise）；**normal path 已無 serial mux** | 低（code 已寫＋已驗一次） | **已落地（非 default；等 default-off/combo）** |
| (a) eager int8_linear per-call weight `.to().contiguous()` / `weight.T.contiguous()` | enqueue 799.9 ms（p86）；device `_to_copy` 可能更多 | ≤0.8 s enqueue；device 或更多 | 要改 comfy_kitchen（owner venv 唯讀）或 vendor；VRAM +~3.6 GB | 待 Phase 89（vendor-touch） |
| (b) activation 量化＋rotation＋input_act（device） | enqueue 1.537 s；device `aten::mul` 1,529 ms／`_to_copy` 2,120 ms per chunk（p86 profiled） | 估 ~2–4 s device | 高：owner venv 唯讀／inductor XPU／parity | 最大潛力、最難 |
| (c) int8 GEMM `_int_mm` | device ~6.9–8.4 s | — | 已 int8 tensor core；無 lever | 無 |
| (d) SDPA | 2.57 s（4.6 %） | ≤1.0 s 上界 | 已 rejected（p85） | 唔做（float-order、效益 < noise） |
| (e) rms_rope | device ~4.86 s | — | 已 fused ck kernel | 無明顯 lever |
| (f) tile/batch 調優 | 已否決（tile-batch 8／enlargement negative） | — | — | 唔 repeat |
| (i) C++ VAE path | standalone 274.85 s（p29） | — | 另立 milestone | 非短期 |
| (j) output_buffer／intermediate_device D2H | 未知 | 未知 | research | 可查 |
| (k) audio VAE CPU-in-thread（NIMNIM NOTES §1.7） | audio 1.8 s 被 hide；p88 gap 2.184（其中 audio join 1.945） | ≤−1.8 s | 需 parity／VRAM／時間檢查；p29 證據 CPU audio ≈ GPU ±3 % | **Phase 89 最高可選（streaming 已成立；此項可令 VAE stage ~58.5 s）** |
| (l) comfy import 2.29（p88）vs 1.81（p86） | 差 0.48 屬冷讀 noise | 0 | — | 噪音；常駐（M2）可消除 |

**結論**：現時已達 **VAE stage 60.345 s／wall 61.646 s（p88 streaming）**，係 streaming 首次成功；decode 55.467 s GPU-bound floor 不變；≤48–54 s 需 decode device 工作 −7–13 s（無安全 lever）。**Roadmap M1.4 誠實 re-scope：VAE stage ≤ 60–62 s（已達）、wall ≤ 62–63 s**；如加 audio-CPU（hide 1.8）可能 ~58.5 s；其餘要 decode device 工作（torch.compile／fused int8 linear）或轉 M2。

---

## 6. Phase 89 建議（優先序）

1. **default-off＋combo 矩陣驗證（最高優先、低風險）**：`P11_VAE_STREAM_MUX` unset／=0 各一次（期望 byte-identical anchors，同 p86）；STREAM_MUX=1 × ASYNC_IO∈{0,1} × AUDIO_THREAD∈{0,1} 4 組合（無 TIMERS）→ G1–G10；`P11_VAE_STREAM_MUX=1`＋未 patch vendor → `DISABLED`＋legacy 正確；fail-closed trip test（強制 timeout／raise）；全 PASS 後再討論 default ON（`_stream_req` default 改 1）。
2. **可選：audio VAE CPU-in-thread**（hide 1.8 s；p88 gap 2.18 中 audio join 1.945）→ 期望 VAE stage ~58.5 s／wall ~59.8 s；需 parity／VRAM。
3. **可選：timeout default 收緊（120 s）／main 解碼後放 sentinel 令 consumer fail-fast**（唔影響 normal path）。
4. **M2 xuan-serve／Plato**（roadmap 下一個 milestone）、**M3 Spectral／Cache**、**M4 XeTLA**。
5. **torch.compile／eager int8 path 研究**（Phase 86 §5b；device 最大項；要 inductor XPU 驗證＋parity）。
6. 可選：output_buffer D2H 線索（Phase 86 §5j）。

---

## 7. 檔案 / 交接

- 報告：`XPU_PORT_PHASE88.md`（本檔）。
- patches（`xpu/phase88/patches/`）：`p88_p87.1_one_line.diff`（963b2188…）、`p88_p11_stream_mux_patcher.py`（ed517639…；＝ p87 fixed patcher）、`README-PHASE88.md`。另 vendor hook／`p87` diff 等見 `xpu/phase87/patches/`（未改，b30098d1… vendor 檔不變）。
- samples（`samples/p88_stream_mux/`）：
  - `scripts/`：`p88_run_vae.sh`（2fc1fd5f…）、`p88_guard.sh`（f2d9ca41…）、`p88_static_runner_check.py`（5facd186…）、`p82_mon_summ.py`。
  - `runs/p88_stream_mux_124f/`：`run.log`、`timings_vae.json`、`env_snapshot.txt`、`gate.log`、`mon.log`（28 RAW samples）、`host_mem.log`（32 samples）、`mon_summary.json`、`rc.txt`（0）、`wall.txt`（61.645711558）、`console.out`；`out/`（mp4 5,429,415 B、wav 662,444 B、5 previews、timings_vae.json）。**大檔 frames_uint8.npy（384 MB）留 B70 `/tmp/xuan-xpu-p88/runs/p88_stream_mux_124f/out/`（唔入 git）。**
  - `README.md`。
- B70 保留：`/tmp/xuan-xpu-p88`（tree：p87 copy＋P87.1 fix；`p88_run_vae.sh`、`p88_guard.sh`、`p88_static_runner_check.py`、`p82_mon_summ.py`、`p87_p11_stream_mux_patcher.py`、`p88_p87.1_one_line.diff`、`vendor_snapshot/`〔patched vae.py b30098d1…；`vae.py.p87.orig` 46834758…〕、`runs/p88_stream_mux_124f/`、`runs/p82_default_res8/out/final_latents.pt`〔a211c114…〕、`p88_tmp/`、`scratch_patch/`、`p88_run_console.out`）；`/tmp/xuan-xpu-p87` 未改（07ac259e… 07ac…、b30098d1…、runs/p87_stream_mux_124f fallback 產物）；`/tmp/xuan-xpu-p85`、`p86`、`p84`、`p83`、`p82`、`p81`、`p75`… 保留未改。
- **未 commit**；工作樹新增：`xpu/phase88/patches/`、`samples/p88_stream_mux/`、`XPU_PORT_PHASE88.md`；既有 `xpu/phase11/p11_run.py`（5e63083b…）未改；既 `xpu/phase87/patches/` 未改。

---

## 8. 合規 checklist

- [x] p88 tree 由 p87 copy；p87/p85/p86/p84/validated tree 未改（guard 內對 p87 tree 07ac259e…、p85 tree 3b70db94… 重新驗 md5）；worktree 原檔未動（只加新檔）；bot-2/NIMNIM 原檔唯讀；未 commit；未傳私密資料。
- [x] env-gated（`P11_VAE_STREAM_MUX=1`；default OFF）；P87.1 一行修正已 apply（07ac259e→a9289b8c；= Phase 87 scratch 逐 byte）；vendor hook 不變（b30098d1…；owner 原檔 46834758… 不變）；無 drift、無 fuzz、無手動 edit。
- [x] 靜態檢查：py_compile／AST／owner-venv import／GUARD PASS／STATIC-RUNNER-CHECK PASS（callback 綁定次序、hook 非 None、fail-closed 4 literal、toggle default off）；`torch.xpu.Event()` constructible；`intermediate_device()==cpu`。
- [x] 安全：單 process／queue／handle（before/after leftover 0）；timeout 900 s INT＋45 s grace（實際 61.646 s）；VRAM < 28 GiB（peak 6,329）；host RAM headroom（avail min 24,731 MiB）；單 xpu-smi 2 s sampler＋host MemAvailable 2 s sampler；before/after gate；**冇 retry**；**1 gated run total**；0 reset（0→0）、0 Oops、0 OOM、0 zombie、healthy 3→3、GPU idle 228 MiB owner healthy；0 事故。
- [x] 任何 kernel launch ≤98,304 WI／SLM≤131,072 B：**無新 kernel／無新 C++／無新 SYCL**（純 Python wrapper＋torch.xpu.Event；torch-xpu 內核為 torch 內建）。
- [x] 輸出 parity：mp4/wav/frames/5 previews 全部 byte-identical to anchors（**streaming 路徑**）；gold parity 不變。
- [x] 文件：`XPU_PORT_PHASE88.md`、`xpu/phase88/patches/`、`samples/p88_stream_mux/`（含 README）。

---

*（本檔由 Phase 88 工作 session 撰寫；所有數字取自 B70 `/tmp/xuan-xpu-p88/runs/p88_stream_mux_124f/` 的 run.log／timings_vae.json／gate.log／mon.log／host_mem.log／mon_summary.json／env_snapshot.txt／rc.txt／wall.txt 與 `samples/p88_stream_mux/` 內的拷貝；Phase 83–87 數字引自 `XPU_PORT_PHASE8x.md` 與 `samples/` 內的對應檔。未 commit。）*
