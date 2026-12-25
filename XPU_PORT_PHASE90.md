# XPU 第九十階段：Phase 90 目前最佳預設之完整 end-to-end 量測（TE cache hit ＋ DiT 8-step ＋ VAE）對照 omni（item 400）

日期：2026-12-26（CST 05:48–06:00；UTC 21:48–22:00）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p90`（由 `/tmp/xuan-xpu-p89` tar copy；**保留**）；`/tmp/xuan-xpu-p89`／`p88`／`p87`／`p82`／`p81`／`p75` 保留未改 · bot-2／NIMNIM 原檔唯讀 · 未改 owner venv／`~/h3-intel`（vendor 唯讀）／系統套件／模型／容器 · 未 reboot/poweroff · 未 build · **冇傳私密資料**。
環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1、oneDNN 2026.1.1、owner venv torch 2.15.0+xpu、xpu-smi 2.2.0、uptime 16:58→17:03（連續、冇 reboot）。**pre-run baseline（21:52:21Z）：resets=0 / Oops=0 / OOM=0 / zombies=0 / healthy=3 / GPU idle 228 MiB / 58 W / 40/40 °C / host avail 29,229 MiB / leftover p11_run=0 / xpu-smi ps nodata=1。**

> **本階段一句話**：p90 tree = p89 tree copy（runner md5 **a0e85412…**＝p82 DiT 預設 micro1 嘅 lib 7451dda5… ＋ p89 VAE 三個 toggle default ON；vendor hook b30098d1…；latents anchor a211c114…；TE cache 502e5330…）＋ 新 gated E2E script（`p90_run_e2e.sh`，CPU-only guard `GUARD: PASS`）；**一次** gated 完整 E2E 序列（**TE cache hit（冇重跑 TE）→ DiT 8-step `--stage dit`（default micro1）→ VAE `--stage vae`（default streaming/async/audio）**，逐階段單 process／單 queue／單 handle）：**rc_dit=0 rc_vae=0、GATE PASS**；**DiT wall 218.970 s**（load 13.35／refiner 0.72／sampler 203.878；forward avg **25,120.4 ms/step**）、**VAE wall 61.993 s**（total 60.616／decode 55.415／mux_s 57.90 overlap／stream_mux enabled、fell_back false、frames 124）；**E2E 總 wall（DiT＋VAE，唔含起步 overhead／TE）＝ 280.963 s** → 對 **omni cold 267.57 s** 差 **+13.39 s（port 慢 5.0%）**、對 **Roadmap M1 ≤245 s** 差 **+35.96 s**；若加 Phase-52 p11 參考之 TE 冷啟動 28.5 s（ESTIMATE），port cold ≈ 309.5 s。**輸出全部 byte-identical anchors**：latents a211c114…、mp4 3a4c13da…、wav d5bb3569…、frames 75ce3e6a…、5 previews 全中；VRAM peak **24,491 MiB**、host avail min **24,718 MiB**、power 400 W、core 68／mem 76 °C、resets 0→0／Oops 0→0／OOM 0→0／zombies 0→0、healthy 3→3。**0 事故、0 retry、1 次 gated E2E total**。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 400，Roadmap M1 決策依據）** | (1) p90 tree full E2E runner（p89 copy；檢查 TE cache／DiT lib／runner stages／VAE audio mux；確認 p82/p89 預設；gold anchor 可用）＋ gated script；(2) 一次 gated 完整序列（TE cache hit → DiT 8-step → VAE；timeout 1200 s INT＋45 s grace；單 process／queue／handle；VRAM<28 GiB；host RAM headroom；monitor/gate；no retry）；(3) 文件／交接，對照 omni267.57 s／M1 245 s，下一步 M2/M3/M4。 |
| **p90 tree（B70 `/tmp/xuan-xpu-p90`，保留）** | `/tmp && tar cf - --exclude=__pycache__ --exclude=p89_tmp --exclude=p88_tmp -C /tmp/xuan-xpu-p89 .` 解到 `/tmp/xuan-xpu-p90`（1.3 GB 含 vendor snapshot）。`work/xpu/phase11/p11_run.py` md5 **a0e85412d35e126956aa902782c81e97**（＝p89：p88 runner a9289b8c… ＋ VAE toggle default-ON flip；`.p88.orig` a9289b8c…、`.p87.1.orig` 07ac259e…、`.p87.orig` 3b70db94…、`.p85.orig` 5e63083b… 帶入）；`build/libp10dit.so` md5 **7451dda597980f80c4d8cfe64706d4e7**（＝p82／p87／p89，`P11_ATTN_MICRO` default=1 嘅 lib；**冇 rebuild**；來源 p82 rebuild `icpx -fsycl` Phase-82 Run 1 用過）；vendor snapshot `comfy/ldm/minimax/vae.py` md5 **b30098d1…**（orig 46834758… = owner 原值，owner vendor 未改）；`runs/p82_default_res8/out/final_latents.pt` sha256 **a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0**；**TE cache `te_124f/`**：`cond.bf16` 502e5330…（307,200 B）、`text_tags.i32` 660ec6bb…、`cond_meta.json` eba60a88…（L=30、text_dim 5120、prompt landscape、mode t2va、te_ckpt qwen3vl int8）→ **齊備**。p90 tree 另有 checks（`p90_run_e2e.sh` md5 **21f22b73…**、`p90_guard.sh` md5 **9b36db61…**）與既有 `p82_*`／`p89_*`／`p88_*` 原檔；**冇 build、冇改 source、冇 commit**。 |
| **可用 stages 檢查** | `p11_run.py` 有 `--stage all/dit/vae`（default all）；`--stage all` 係同一 process 內 DiT→VAE，但 p10 DiT 權重（18.5 GiB）唔會釋放，sample 註明 same-process peak ~29.8 GiB **＞ 28 GiB 安全線** → **唔用 `--stage all`**；改用**兩段次序執行**：`--stage dit`（saves `final_latents.pt` + `timings_dit.json`，exit 釋放權重）→ gate 驗 latents sha256 == a211c114… → `--stage vae --latents-pt <run>/out/final_latents.pt`（p89 default toggles ON；vendor snapshot hook）。**TE**：`p11_run.py` 冇 TE stage——TE 只係 `--te-dir` 讀 cache（`orch` 第一步印 `TE: L=30 text_dim=5120 tags=torch.Size([30]) prompt=…`）；TE encoder `work/xpu/phase8/p8_te.py` 存在（cold 參考 28.5 s 係 Phase-52 p11 數字）但**本階段唔重跑 TE**（cache 可用 → **TE cache hit**）。**實際 included stages：TE cache hit（唔計 wall）→ DiT `--stage dit` → VAE `--stage vae`**；嚴格逐階段（同一時間只有一個 GPU process）；同 p82／p89 相同 runner／lib／vendor，冇額外整合需要。 |
| **靜態 guard（CPU／冇 GPU kernel）** | `p90_guard.sh` → **GUARD: PASS**：md5 identity（p89 tree runner a0e85412… 未改、p82／p89 tree lib 7451dda5… 未改、p90 runner＝a0e85412…、`.p88.orig` a9289b8c…、vendor b30098d1…、owner vendor 46834758…、lib 7451dda5…）；latents anchor a211c114…；TE hashes；AST（p11_run／vae／p8_te／p6_layout）；stages all/dit/vae＋`--te-dir` cache、冇 TE stage；p89 default-ON literals（STREAM_MUX／ASYNC_IO／AUDIO_THREAD `!= "0"`；TIMERS `== "1"`）、P87.1 binding 次序、fail-closed literals；runner 唔讀 `P11_ATTN_MICRO`（default 1 喺 lib `kMicroDefault`）；vendor snapshot import + `on_chunk_finalize`；script：`unset P11_ATTN_MICRO`／`unset P11_VAE_*`、`P10_VSCALE=0.000244140625`、`timeout -k 45 --signal=INT`、`--stage dit`×1＋`--stage vae`×1、無 `--stage all`／skip-vae、`bash -n`。 |
| **Run 1（唯一 gated E2E run）`e2e_default_124f`** | `bash ./p90_run_e2e.sh e2e_default_124f 1200 8 res_multistep`：script 只 export `PYTHONUNBUFFERED=1 P87_VENDOR=/tmp/xuan-xpu-p90/vendor_snapshot/ComfyUI`、`P10_VSCALE=0.000244140625`；**unset** `P11_ATTN_MICRO`／`P11_ATTN_MICRO_ALIAS`／`P11_ATTN_MICRO_CHUNK`／`P10_USE_FUSED_KV`／`P10_USE_FUSED_MLP`／`P86_VAE_DECODE_PROF`／`P11_VAE_STREAM_MUX`／`P11_VAE_TIMERS`／`P11_VAE_ASYNC_IO`／`P11_VAE_AUDIO_THREAD`／`P11_VAE_STREAM_TIMEOUT_S`（→ lib default micro1；VAE 3 toggles default ON、TIMERS OFF）。cell：1344×768／124f／res8／res_multistep／seed 4242／nlayers 50／chunk 0（lib default 8192）／`--dit-lib $R/build/libp10dit.so`／`--audio-carry official`／name `xuan_p90_e2e_default_124f`。**序列**：TE cache hit（`cond.bf16` sha256 502e5330…；冇 TE stage）→ `--stage dit`（timeout 1200 s）→ gate latents sha256 → `--stage vae`（timeout 1200 s）。**rc_dit=0、rc_vae=0、GATE: PASS**（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3）。 |
| **DiT stage（`--stage dit`，default micro1）** | **wall 218.970 s**（rc=0）；`[orch] DiT part: 218.0s (load 13.3s, text_refiner 0.72s, sampler 203.9s)`；**dit_load_s 13.345**（比 p82 Run1 8.82 多 4.5 s＝page-cache 冷／I/O，非 compute）、text_refiner 0.722、p10_reset 0.022、p10_mem **[18,470.8, 2,808.2, 21,279.1] MiB**（chunk 8192＝micro1＋alias，同 p82）、**sampler_s 203.878**、total_before_vae_s 218.023。**forward avg 25,120.4 ms/step**（[25123.7, 25055.3, 25110.4, 25121.1, 25138.9, 25144.9, 25142.5, 25126.7]；min 25,055.3／max 25,144.9）→ 比 Phase82 default 25,137.2 −16.8 ms/step（−0.07%，噪音內；同 p81 B2 25,165.5 −45.1）、比 p75 old 26,069.7 −949.3（−3.64%）；attn avg **16,917.6**／kv 3,422.1／mlp 3,405.4／upload 39.0（step0 91.0）／final 90.3（step0 138.6）／embed 180.3。sampler = forward sum 200.964＋final 0.722＋embed 1.442＋upload 0.312＋~0.44；**log 無 traceback、無 FAILED／DISABLED**；`ORCH] --stage dit/--skip-vae: stopping after latents` 有。**latents sha256 a211c114… = anchor ✓（bit-identical）**。 |
| **VAE stage（`--stage vae`，default toggles ON，唔設任何 `P11_VAE_*` env）** | **wall 61.993 s**（rc=0）；timings_vae：video load 0.103／**video decode 55.415**／**mux_s 57.8967（streaming consumer，與 decode 重疊）**／**total_s 60.6156**；`stream_mux: {"enabled": true, "fell_back": false, "frames": 124}`；log：`stream mux: enabled (frames=124, 1344x768, chunks via on_chunk_finalize)` → `video decoded 55.4s shape=(1, 124, 768, 1344, 3)` → `audio decoded 1.8s shape=(1, 165600, 2)` → `wrote …mp4 (5.43 MB) in total 60.6s`；無 traceback／無 fallback。對 Phase89 default（wall 61.710／total 60.405／decode 55.465）＋0.28／＋0.21／−0.05 s＝噪音。`P11_VAE_TIMERS` 維持 OFF（無 p84_segments）。 |
| **E2E 總 wall／對照** | **DiT＋VAE = 218.970 + 61.993 = 280.963 s**（E2E 兩段 wall；唔含 script 起步、TE cache hit 讀檔、p11 import/overhead；兩個 stage 各自嘅 python 起動已包喺 wall 內）。對 **omni cold 267.57 s（server `Prompt executed in 267.57 seconds`）→ port 慢 13.39 s＝+5.0%（1.050×）**；對 **Roadmap M1 ≤245 s → 差 35.96 s（+14.7%）**。**唔同口徑提示**（Phase52）：omni cold 含全部 model load（TE 14.96 GB＋DiT 20.0 GB＋VAE×2）＋TE encode＋184 s 8-step bar＋VAE/mux；port 280.96 s 唔含 TE（cache hit；cold TE 28.5 s ESTIMATE → port cold ≈ 309.5 s＝port 慢 41.9 s／1.157×），port 有 dit_load 13.345 s。若同 Phase-52 port cold 298.11 s（26.21 s/step 舊 path，唔含 TE）比：−17.15 s（micro1 −8.0 s DiT + streaming/host toggles −7.0 s VAE 級、＋load 差）。 |
| **輸出 parity（byte-level）** | **DiT latents** `final_latents.pt` sha256 **a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0** = anchor ✓；**mp4** `xuan_p90_e2e_default_124f.mp4` **3a4c13dad9d8416860637d7f26287352b2ee2d1dddb29ee95303b06378f0f0e1**（5,429,415 B）✓；**wav** **d5bb3569ade45bfb6bd202b973345b192b41266c2040005d462b4ab7cbb6f07d**（662,444 B）✓；**frames_uint8.npy** **75ce3e6abce2bb6de572dac304f06d9cc50ce9fe21c96e4198dc3376feeb3dc4**（383,975,552 B；留 B70）✓；**previews ×5** 全中（2e372494…、e6eed331…、ec59a466…、5284dc11…、a0b78a1d…）✓。finite：DiT log 每步 `finite=True/True`；VAE log `latents … finite=True/True`。gold parity relL2 0.0387／cos 0.9994 引 Phase50／75（本階段冇重算 CPU gold）。→ **一樣嘅輸入、一樣嘅 outputs：bit-identical anchors。** |
| **monitor（2 s xpu-smi 124 samples ＋ host 142 samples）** | **VRAM peak 24,491 MiB**（top3 24,299／24,299／24,491；avg 19,024.1）→ **≤25.0 GiB ✓、<28 GiB ✓（餘 ~3.5 GiB）**；**host avail min 24,718 MiB**（max 29,252）→ headroom ~24.1 GiB，冇 OOM；**power peak 400 W**（avg 320.9）；**core peak 68 °C／mem 76 °C**；util peak 100 %（avg 92.4 %）。VAE 段 VRAM 6,296 MiB 級（Phase89 同 6,296）；DiT 段 24,491＝同 Phase82。兩個 stage 中間 VRAM 回 idle 228 MiB（after_dit snapshot）。 |
| **gates / health** | gate.log baseline（21:52:21Z：resets 0／oops 0／oom 0／zombies 0／healthy 3／avail 29,229／util 0／58 W／40 °C core、40 °C mem／415 MiB〔avg 322 min 228 max 415〕／leftover 0）→ after_dit（21:56:01Z：0／0／0／0／healthy 3／avail 29,261／72 W／58／70 °C／415／leftover 0）→ after_vae（21:57:04Z：0／0／0／0／healthy 3／avail 28,747／74 W／53／64 °C／228／leftover 0）→ `RESET 0→0 OOPS 0→0 OOM 0→0 ZOMBIES 0→0` → `GATE: PASS (rc_dit=0 rc_vae=0 …)`。收尾（21:58:03Z）：resets 0／oops 0／oom 0／zombies 0／healthy 3／util 0／58–59 W／44 °C core、48 °C mem／GPU idle 228 MiB／avail 29,312 MiB（29,312,xxx kB）／leftover p11_run=0。**0 事故（冇 segfault/timeout/reset 0→1/Oops/OOM/SSH hang），0 retry，1 gated E2E（2 stages，次序執行），keep boot／owner healthy。** |
| **結論／下一步（M2/M3/M4）** | **目前最佳預設 E2E = 280.96 s（TE cache hit＋DiT micro1＋VAE default streaming）**：port 相對 omni cold 267.57 s **仍慢 13.39 s（5.0%）**；對 M1 ≤245 s **差 35.96 s**。gap 分解（同口徑、唔含 TE）：**DiT stage 218.97 s vs omni 8-step bar 184 s → +34.97 s（其餘 omni 83.6 s＝TE+load+VAE+mux 包喺內，唔可直接對）**；port 8-step forward 25,120 ms/step vs omni 23.0–23.6 s/step → 慢 1.5–2.0 s/step（DiT forward 係最大 gap，~12–16 s）。VAE stage 61.99 s 已係 decode GPU-bound floor（55.4 s）；dit_load 13.35 s（vs p82 8.82，＋4.5 s I/O noise；warm cache 時 ~8.8 s）。**下一步：M2 xuan-serve／Plato Keys（移除 per-stage load／overhead；TE 唔再係 progression）、M3 Spectral Tracing＋Block Cache（砍 DiT forward 計算量；唯一能關掉 ~12–16 s step gap 嘅 lever）、M4 XeTLA／ESIMD XMX 取代 closed sidecar（最大但最長）。** 可選細項：audio CPU-in-thread（~−1.8 s）、VAE decode oneDNN 大 tile。 |

---

## 1. 背景／本階段目標（item 400）

- Phase 82（`XPU_PORT_PHASE82.md`）：`P11_ATTN_MICRO` default=1（lib 7451dda5…）；no-env 8-step DiT GATE PASS、forward avg 25,137.2 ms/step（−3.58% vs p75 old）、VRAM 24,491 MiB≤25 GiB、latents a211c114… bit-identical。
- Phase 89（`XPU_PORT_PHASE89.md`）：VAE host toggles／streaming mux default ON（`P11_VAE_STREAM_MUX`／`P11_VAE_ASYNC_IO`／`P11_VAE_AUDIO_THREAD`）；no-env default VAE wall 61.710 s／total 60.405／decode 55.465；outputs byte-identical anchors（mp4 3a4c13da…、wav d5bb3569…、frames 75ce3e6a…）。
- Phase 52（`XPU_PORT_PHASE52.md`）：omni 官方 stack cold＝server `Prompt executed in 267.57 s`（client 271.68 s；8-step progress bar 184 s、~23.0–23.6 s/step；VRAM peak 28,805 MiB；host avail min 14,767 MiB）；port 對照 old path cold 298.11 s／warm 292.65 s（唔含 TE；TE 冷啟動 28.5 s 為 p11 參考 ESTIMATE）。
- Roadmap M1（`ROADMAP.md`）：E2E ≤245 s、DiT ≤22.8 s/step、VRAM ≤25.0 GiB、gold parity。
- **未曾有同一 session 量到嘅完整 E2E（TE＋DiT 8-step＋VAE）總 wall**。本階段：p90 tree（p89 copy）＋ gated E2E runner → **一次** gated 完整序列 → 量各 stage wall／timings／VRAM／host／power／temp／resets／health → 輸出 parity → 對照 omni／M1 → 文件／交接。超出範圍（未做）：唔重跑 TE encoder、唔做第二個 run／其他 shape、唔 build、唔 commit、唔改 validated tree／owner／系統。

---

## 2. 設定（B70 `/tmp/xuan-xpu-p90`）

### 2.1 Tree 準備

- `cd /tmp && tar cf - --exclude=__pycache__ --exclude=p89_tmp --exclude=p88_tmp -C /tmp/xuan-xpu-p89 . | (mkdir -p /tmp/xuan-xpu-p90 && cd /tmp/xuan-xpu-p90 && tar xf -)`；確認 p89 tree 未改（runner a0e85412…、lib 7451dda5…）。
- p90 tree 內容：`work/xpu/{phase11,phase8,phase6,...}`、`build/libp10dit.so` 7451dda5…、`vendor_snapshot/ComfyUI`（vae.py b30098d1…）、`runs/p82_default_res8/out/final_latents.pt` a211c114…、`te_124f/`（cond.bf16 502e5330…、text_tags.i32 660ec6bb…、cond_meta.json eba60a88…）、`runs/`（p82_default_res8、p89_vae_default_124f 帶入）。p90 唯一新增檔案：`p90_run_e2e.sh`（21f22b73…）、`p90_guard.sh`（9b36db61…）（本機 `xpu/phase90/patches/` 同步）。
- **p89（validated）／p88／p87／p82 全部未改**；**冇 build**（lib 7451dda5… 直接用 p82／p89 tree 同一份）；**冇改 source**；**冇 commit**；owner venv／`~/h3-intel`／vendor／系統套件／模型／容器未改。

### 2.2 Stages（實際 included stages）

| stage | 是否真的跑 GPU | 機制 | wall |
|---|---|---|---|
| TE | **TE cache hit（冇重跑）** | `p11_run.py --te-dir te_124f` 讀 `cond.bf16`／`text_tags.i32`（log `TE: L=30 text_dim=5120 tags=torch.Size([30]) prompt=…`）；`p8_te.py` 唔執行 | 唔計（cache 讀 ~0.1 s 級） |
| DiT 8-step | 是（`--stage dit`） | `libp10dit.so` 7451dda5…；`P11_ATTN_MICRO` unset → lib default micro1（alias 1、chunk 8192）；p10_reset chunk=0 → ws 2,808.2 MiB | **218.970 s** |
| VAE | 是（`--stage vae --latents-pt <run>/out/final_latents.pt`） | p89 default toggles（STREAM_MUX／ASYNC_IO／AUDIO_THREAD `!= "0"`；TIMERS OFF）；vendor snapshot `on_chunk_finalize` hook；fail-closed fallback | **61.993 s** |
| **E2E** | — | **TE cache hit → DiT → VAE（嚴格次序，單 process／queue／handle；同一時間 1 個 GPU process）** | **280.963 s** |

- **唔用 `--stage all`**：`p11_run.py` 有 default all（同一 process 內 DiT→VAE＋mux），但 p10 權重 18.5 GiB 唔釋放，runner docstring 明示 same-process peak ~29.8 GiB ＞ 28 GiB 安全線；所以照 p82／p89 相同做法分兩個 process（`--stage dit` 寫 `final_latents.pt` 後 exit，`--stage vae` 讀取）。兩段次序執行，中間 gate 驗 latents sha256 == a211c114…（唔中即停，唔跑 VAE）。
- **Runner**：`xpu/phase90/patches/p90_run_e2e.sh` ＝ `p90_run_e2e.sh`（B70 `/tmp/xuan-xpu-p90/p90_run_e2e.sh`）：baseline clean gate（resets＝oops＝oom＝zombies＝0 否則 exit 4 唔跑）→ 2 s xpu-smi sampler（`mon.log`）＋ 2 s host MemAvailable sampler（`host_mem.log`）→ before snapshot → TE cache hit 行 → `timeout -k 45 --signal=INT 1200` `--stage dit` → snap after_dit＋check rc／latents stop line／final_latents.pt／sha256 anchor → 若 OK：`timeout -k 45 --signal=INT 1200` `--stage vae` → snap after_vae＋check rc／stream_mux default invariants／video decoded／audio decoded／無 fallback／mp4＋wav 有 → outputs sha256 → RESET/OOPS/OOM/ZOMBIES before vs after → `GATE: PASS/FAIL`。唔 retry。

### 2.3 靜態 guard（CPU、冇 GPU kernel）

- `p90_guard.sh` → **GUARD: PASS**（md5 identity ×11、latents anchor、TE hashes、AST、stages、p89 default-ON literals、P87.1 binding、fail-closed literals、runner static checks、`bash -n`）；詳細見 §0 表同 `xpu/phase90/patches/README-PHASE90.md`。

---

## 3. 一次 gated 完整 E2E run（`e2e_default_124f`）

### 3.1 命令與環境

- `cd /tmp/xuan-xpu-p90 && bash ./p90_run_e2e.sh e2e_default_124f 1200 8 res_multistep`（script 4 args：tag、timeout 1200 s、steps 8、sampler res_multistep）。
- export：`PYTHONUNBUFFERED=1`、`P87_VENDOR=/tmp/xuan-xpu-p90/vendor_snapshot/ComfyUI`、`P10_VSCALE=0.000244140625`（2^-12）。**unset** `P11_ATTN_MICRO`（→ lib default micro1）、`P11_ATTN_MICRO_ALIAS`、`P11_ATTN_MICRO_CHUNK`、`P10_USE_FUSED_KV/MLP`、`P86_VAE_DECODE_PROF`、`P11_VAE_STREAM_MUX/TIMERS/ASYNC_IO/AUDIO_THREAD/STREAM_TIMEOUT_S`（→ p89 defaults）。env snapshot：`samples/p90_e2e/runs/e2e_default_124f/env_snapshot.txt`。
- cell：`--frames 124 --width 1344 --height 768 --steps 8 --sampler res_multistep --seed 4242 --nlayers 50 --chunk 0 --dit-lib /tmp/xuan-xpu-p90/build/libp10dit.so --name xuan_p90_e2e_default_124f`；DiT `--te-dir te_124f`；VAE `--latents-pt runs/e2e_default_124f/out/final_latents.pt`。
- timeout：`timeout -k 45 --signal=INT 1200` 每個 stage（實際 DiT 218.97 s、VAE 61.99 s，遠低於 1200 s；INT＋45 s drain grace、冇 SIGKILL in-flight）。

### 3.2 結果（rc/gate）

- `rc_dit=0`、`rc_vae=0`；`GATE: PASS (rc_dit=0 rc_vae=0, resets 0->0, oops 0->0, oom 0->0, zombies 0->0)`；console（`samples/p90_e2e/logs/runs_p90_console.out`）同 gate.log 見 samples。
- 無 traceback／無 `stream mux FAILED`／無 `DISABLED`；DiT log `stopping after latents` 有；VAE log `stream mux: enabled (frames=124 …)`、`video decoded`、`audio decoded` 有。

### 3.3 Timing 明細

| 階段 | 項目 | 值 |
|---|---|---|
| DiT（wall **218.970 s**） | dit_load_s | 13.345 s（p82 Run1 8.82 → ＋4.5 s，page-cache 冷；cap: `p10 DiT loaded (50 layers + top): 13.35s`） |
| | text_refiner_s | 0.722 s |
| | p10_reset_s／p10_mem_mib | 0.022 s／[18,470.8, 2,808.2, 21,279.1] MiB（weights/ws/total；ws 2,808.2＝chunk 8192 micro1＋alias） |
| | sampler_s | 203.878 s |
| | **forward_ms avg（8）** | **25,120.4 ms/step**（min 25,055.3／max 25,144.9；[25123.7, 25055.3, 25110.4, 25121.1, 25138.9, 25144.9, 25142.5, 25126.7]） |
| | attn_ms avg | 16,917.6（[16780.1, 16895.7, 16935.8, 16928.2, 16955.6, 16951.2, 16952.4, 16941.7]） |
| | kv_ms avg／mlp_ms avg | 3,422.1／3,405.4 |
| | upload_ms avg／final_ms avg／embed_ms avg | 39.0（step0 91.0）／90.3（step0 138.6）／180.3 |
| | 合計檢查 | forward sum 200.964＋final 0.722＋embed 1.442＋upload 0.312＋~0.44＝sampler 203.878 ✓ |
| | total_before_vae_s | 218.023 s（loader＋refiner＋sampler＋embed 等） |
| | latents sha256 | **a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0** ✓ |
| VAE（wall **61.993 s**） | video_vae_load_s | 0.103 s |
| | video_vae_decode_s | **55.415 s** |
| | mux_s（streaming consumer，與 decode 重疊） | **57.8967 s** |
| | total_s（vae stage） | **60.6156 s** |
| | stream_mux | `{"enabled": true, "fell_back": false, "frames": 124}` |
| | log 行 | `video decoded 55.4s shape=(1, 124, 768, 1344, 3) range=[0.000,1.000]`；`audio decoded 1.8s shape=(1, 165600, 2)`；`wrote …mp4 (5.43 MB) in total 60.6s` |
| **E2E** | **DiT wall＋VAE wall** | **280.963 s**（TE cache hit 唔計 wall；script 起步、TE 讀檔唔計） |

### 3.4 Monitor／資源

- 2 s xpu-smi 124 samples、host 142 samples（`mon_summary.json`）：**VRAM peak 24,491 MiB**（top3 24,299／24,299／24,491；avg 19,024.1）；**host avail min 24,718 MiB**（max 29,252）；**power peak 400 W**（avg 320.9）；**core peak 68 °C／mem 76 °C**；**util peak 100 %（avg 92.4 %）**。
- 分界：DiT 段 VRAM 24,491 MiB（同 Phase82）；after_dit snapshot GPU 回 idle 228 MiB（avg 322 min 228 max 415）；VAE 段 VRAM 6,296 MiB 級（Phase89 同）；host avail 全程 ≥ 24,718 MiB（headroom ~24 GiB；omni cold 最低 14,767 MiB 係對照）。
- **<28 GiB ✓**（餘 ~3.5 GiB）；**host RAM 31 GB headroom ✓**；**單 process／queue／handle**（每個 stage 一個 p11_run.py，次序執行，唔重疊）。

### 3.5 Gates／health

- baseline（21:52:21Z 前 gate）：resets 0／oops 0／oom 0／zombies 0／healthy 3／avail 29,229 MiB／util 0／58 W／core 40 °C／mem 40 °C／GPU 415 MiB〔avg 322 min 228 max 415〕／leftover p11_run=0／xpu-smi ps nodata=1。
- after_dit（21:56:01Z）：0／0／0／0／healthy 3／avail 29,261／72 W／58／70 °C／415 MiB；leftover 0。
- after_vae（21:57:04Z）：0／0／0／0／healthy 3／avail 28,747／74 W／53／64 °C／228 MiB；leftover 0。
- 總帳：`RESET 0→0 OOPS 0→0 OOM 0→0 ZOMBIES 0→0`；healthy 3→3。
- 收尾（21:58:03Z）：resets 0／oops 0／oom 0／zombies 0／healthy 3／util 0／58–59 W／44 °C core、48 °C mem／GPU idle 228 MiB／avail 29,312 MiB／leftover p11_run=0；uptime 17:03（連續、冇 reboot）；keep boot／owner healthy。
- **0 事故（冇 segfault／timeout／reset 0→1／Oops／OOM／SSH hang）；0 retry；1 gated E2E（2 stages，次序執行）；timeout 1200 s INT＋45 s grace 未觸發。**

### 3.6 輸出 parity vs anchors

| output | sha256 | vs anchor |
|---|---|---|
| `final_latents.pt`（DiT） | a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0 | anchor a211c114… ✓（bit-identical；同 p82 default／p81 B2／p75 old_res8） |
| `xuan_p90_e2e_default_124f.mp4`（5,429,415 B） | 3a4c13dad9d8416860637d7f26287352b2ee2d1dddb29ee95303b06378f0f0e1 | anchor 3a4c13da… ✓（streaming-path mp4） |
| `xuan_p90_e2e_default_124f.wav`（662,444 B） | d5bb3569ade45bfb6bd202b973345b192b41266c2040005d462b4ab7cbb6f07d | anchor d5bb3569… ✓ |
| `frames_uint8.npy`（383,975,552 B；留 B70） | 75ce3e6abce2bb6de572dac304f06d9cc50ce9fe21c96e4198dc3376feeb3dc4 | anchor 75ce3e6a… ✓ |
| preview_000/031/062/093/123.png | 2e372494…／e6eed331…／ec59a466…／5284dc11…／a0b78a1d… | 全中 ✓ |
| finite | DiT log 每步 `finite=True/True`；VAE log `latents … finite=True/True` | ✓ |
| gold parity（CPU gold；引 Phase50／75） | relL2 0.0387／cos 0.9994 | 本階段冇重算（引用） |

→ **本階段 E2E 嘅 outputs 同 anchors byte-identical**；冇任何差異需要記錄。

---

## 4. 對照（Phase 52／75／82／88／89／omni／Roadmap M1）

### 4.1 階段對照（同 cell：1344×768／124f／res8／seed 4242）

| 版本 | DiT wall（load/refiner/sampler） | forward avg ms/step | VAE wall（decode/total） | E2E wall | 備註 |
|---|---|---|---|---|---|
| Phase 52 port cold（old path） | 226.909（11.341/0.898/211.997） | 26,141 | 71.205（55.540/69.858） | **298.114**（唔含 TE） | 舊 path；VAE default off（decode＋mux 串行） |
| Phase 52 port warm（old path） | 223.61（9.17/0.81/212.44） | 26,206 | 69.05（55.54/…） | 292.65 | 同上 |
| Phase 75 old_res8（`MICRO=0`） | 221.98（wall） | 26,069.7 | 唔在範圍 | — | DiT only |
| Phase 75 micro3_res8 | 213.99（wall） | 25,068.9 | 唔在範圍 | — | DiT only |
| Phase 82 default（micro1） | 214.41（wall；8.82/0.73/203.9） | 25,137.2 | 唔在範圍 | — | DiT only；VRAM 24,491 |
| Phase 88 VAE streaming（env 開啟） | — | — | 61.646（55.467/60.345） | — | env 顯式 toggle |
| Phase 89 VAE default（唔設 env） | — | — | **61.710**（55.465/60.405） | — | default ON |
| **Phase 90 E2E default（本階段）** | **218.970**（13.345/0.722/203.878） | **25,120.4**（−16.8 vs p82） | **61.993**（55.415/60.616） | **280.963**（TE cache hit；唔含 TE） | 1 run；GATE PASS；all byte-identical |
| omni 官方 stack cold（Phase52） | 8-step bar 184 s（~23.0–23.6 s/step） | — | VAE＋mux 包喺剩餘 83.6 s | **267.57**（server；client 271.68；**含** TE＋全部 load＋VAE） | 唔同口徑；TE nvfp4-awq vs port int8 |
| **Roadmap M1 目標** | ≤22.8 s/step | — | — | **≤245** | VRAM≤25.0 GiB、gold parity |

### 4.2 差距／還剩幾秒

- **對 omni cold 267.57 s**：port **280.963 s** → **＋13.39 s（＋5.0%；1.050×）**。口徑 caveat：omni cold 含 TE（nvfp4-awq，唔同量化）＋全部模型 load＋184 s 8-step bar＋VAE/mux；port 280.963 s 係 TE cache hit（唔含 TE；cold TE 28.5 s 係 Phase-52 p11 參考 ESTIMATE → 若加：port cold ≈ **309.5 s**，慢 omni 41.9 s／1.157×），含 dit_load 13.345 s（p82 同庫 8.82 → page-cache 冷 ＋4.5 s）。
- **對 Roadmap M1 ≤245 s**：**差 35.96 s**（＋14.7%）。其中 DiT 8-step forward 200.964 s（25,120.4×8）係主體；DiT stage 218.97 s vs omni 8-step bar 184 s → **＋34.97 s**（DiT forward 慢 ~1.5–2.0 s/step→~12–16 s＋dit_load 13.345 s＋refiner/embed ~2.9 s）；VAE stage 61.99 s（decode GPU-bound 55.4 s）。**想進到 ≤245 s 必須同時處理：DiT forward（∼−12–16 s 級）＋load/overhead（∼−5–13 s 級）＋VAE（∼−2 s 級）**。本階段冇新 lever；Phase 89 已誠實 re-scope M1.4 VAE ~60.4 s total 為 floor。
- **同 Phase-52 port cold（298.114，唔含 TE）**：−17.15 s（micro1 DiT −8.0 s 級、VAE streaming/toggles −7.0 s 級、load 差）；**同 Phase-52 port warm（292.65）**：−11.69 s。
- **同 Phase 82 DiT wall（214.41）**：＋4.56 s＝全部係 dit_load（13.345 vs 8.82）；sampler 203.878 vs 203.88 相同；forward avg 25,120.4 vs 25,137.2（噪音內、方向一致）。**同 Phase 89 VAE wall（61.710）**：＋0.283 s＝噪音（decode 55.415 vs 55.465、total 60.616 vs 60.405）。

---

## 5. 限制／事故

- **TE 冇重跑**：TE cache hit（`te_124f` 已存在；`p11_run.py` 冇 TE stage）；TE cold（28.5 s）只係 Phase-52 p11 參考 ESTIMATE，唔係本階段實測；omni TE 量化（nvfp4-awq）vs port int8 → TE 唔可比。
- **E2E wall 定義**：兩段 wall 相加（DiT＋VAE），唔含 script 起步、TE cache 讀檔、p11 import 等少 overhead；兩個 stage 各自 python 起動已包喺 wall 內。**唔係單一 process 全程**（`--stage all` 會 29.8 GiB 超線）；按 Phase52 串接但只做一次順序完整流程。
- **dit_load 13.345 s**（vs p82 8.82）：page-cache 冷（本 run 前一個 process 係 VAE、之前 run 係幾十分鐘前）；p82／p89 冇更動模型檔；唔影響 parity。warm 後估計 ~9 s（同 Phase52 warm 9.17）。
- **omni 對照**：omni cold 267.57 s 係 Phase 52 量嘅 server `Prompt executed`（client 271.68 s；cold、全新容器、含 TE＋load＋VAE）；唔係本階段重跑；n=1、冷熱狀態／量化唔同 → 只可講「stack 級」對照。
- **VAE decode 55.4 s**：GPU-bound floor（Phase86 profiling 結論）；mux_s 57.90 係 streaming consumer 與 decode 重疊、唔可相加。
- **0 事故、0 retry、1 gated E2E（2 stages）**；baseline clean；收尾 B70 healthy（resets 0／oops 0／oom 0／zombies 0／healthy 3／GPU idle 228 MiB／avail 29,312 MiB／leftover 0）；**keep 開機**；`/tmp/xuan-xpu-p90` 保留；**未 commit**；**冇傳私密資料**。
- samples 冇放 frames_uint8.npy（384 MB）／mp4（5.4 MB）／wav（0.66 MB）——留 B70 `/tmp/xuan-xpu-p90/runs/e2e_default_124f/out/`；samples 只放 logs／timings／gate 等小檔（同 p82 慣例）。

---

## 6. 下一步建議（M2／M3／M4）

1. **M2 xuan-serve／Plato Keys**：審視 per-stage load／overhead（dit_load 8.8–13.3 s、p11 起動、TE cache 管理）同請求服務化；本階段 E2E 280.96 s 中 load／refiner／overhead 部份（~18 s）係主要非 compute 開支；Plato Keys 對應 cache／key 管理（依 roadmap 由 bot 同步設計）。
2. **M3 Spectral Tracing／Block Cache**：對 closed sidecar 嘅 attention／DiT forward 做計算量削減（Spectral tracing 餵入量化；Block Cache 重用 KV／block）——係唯一直接關掉 DiT forward 25,120 ms/step vs omni 23.0–23.6 s/step 差（~12–16 s）嘅 lever；對 M1 ≤245 s 係必需。
3. **M4 XeTLA／ESIMD XMX**：取代 closed sidecar（現時 dense f16 SDPA sidecar，attn 16.9 s/step）；最大槓桿、最長周期；未走 XMX DPAS 前唔好硬寫標準 SYCL FlashAttention（~14.9× 慢，已證）。
4. **可選小項**：audio CPU-in-thread（Phase 89 建議，~−1.8 s）；VAE decode oneDNN 3D conv ndhwc／大 tile（55.4 s floor，需 device 工作 −7–13 s，無安全 lever）；timeout 收緊／sentinel；`P11_VAE_STREAM_MUX=0` combo 矩陣／fail-closed trip test（Phase 88 遺留）；dit_load warm-cache 量測。

---

## 7. 交付物（未 commit）

- `XPU_PORT_PHASE90.md`（本檔）；`xpu/phase90/patches/{p90_run_e2e.sh, p90_guard.sh, README-PHASE90.md}`；`samples/p90_e2e/runs/e2e_default_124f/{gate.log, env_snapshot.txt, mon.log, mon_summary.json, host_mem.log, run_dit.log, run_vae.log, rc_dit.txt, rc_vae.txt, wall_dit.txt, wall_vae.txt, out/timings_dit.json, out/timings_vae.json}`、`samples/p90_e2e/logs/runs_p90_console.out`。
- B70：`/tmp/xuan-xpu-p90`（保留；含 `runs/e2e_default_124f/out/{final_latents.pt, frames_uint8.npy, preview_*.png, mp4, wav, timings_*}`）；`/tmp/xuan-xpu-p89`／`p88`／`p87`／`p82`／`p75` 原樣保留；**未 commit、未改 owner／系統／容器、B70 開機 healthy**。
