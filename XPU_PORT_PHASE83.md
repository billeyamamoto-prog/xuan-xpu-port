# XPU 第八十三階段：Roadmap M1.4 — VAE Decode 重建 + 安全 profiling baseline（Phase-52 VAE stage，item 320）

日期：2026-12-26（CST 02:16–02:24；UTC 18:16–18:24）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p83`（由 `/tmp/xuan-xpu-p82` `cp -a` 派生；**保留**）；`/tmp/xuan-xpu-p82`、`/tmp/xuan-xpu-p81`、`/tmp/xuan-xpu-p75`…保留未改 · bot-2 / NIMNIM 原檔唯讀 · 未改 owner venv／`~/h3-intel`／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit。
環境：B70 Arc Pro B70（256 CU）、oneAPI DPC++ 2026.2.1、oneDNN 2026.1.1、owner venv torch 2.15.0+xpu、xpu-smi 2.2.0、uptime 13:22→13:29（連續、冇 reboot）。**pre-run baseline（02:19 CST／18:19Z）resets=0 / Oops=0 / OOM=0 / zombies=0 / healthy=3 / GPU idle 228–415 MiB（xpu-smi stats 取樣；415 為前次 1 s 殘留，idle 基準同 p82） / temp 42 °C / host avail 29.1 GiB / xpu-smi ps nodata=1 / leftover p11_run=0。**

> **本階段一句話**：由 p82 `cp -a` 得 `/tmp/xuan-xpu-p83`（**冇改任何 source**）；先在 worktree/owner vendor 重新確認 Phase-52 VAE stage 的真實路徑係 **vendored ComfyUI Python**（`comfy.sd.VAE.decode` → `comfy.ldm.minimax.vae.MiniMaxH3VideoVAE.decode/decode_temporal/tiled_decode/_decode_tile_row`），而 `R9700_VAE_PROFILE` 只存在於 worktree `src/codecs/video_vae` 的舊 HIP 風格 lib（**唔在 p82/p83 tree、vendor 冇任何 profile toggle**）→ 本階段係「Proﬁling baseline（outer timings）＋ 結構量測＋ blocker 記錄」，**未做內部 per-stage（H2D/ViT/conv3d/GN+SiLU/layernorm/reorder/D2H/blend/finalize）拆解**（需要改 read-only vendor 或重建舊 HIP stack，見 §4）。新寫 `p83_run_vae.sh`（gated runner，同 p82 同一套 gate/monitor/timeout，single process、timeout 900 s INT＋45 s grace、no retry）→ **一個 gated GPU run（`p83_vae_default_124f`）**：rc=0、GATE PASS、wall 70.968 s；**video VAE load 0.175 s / decode 55.526 s / audio load 0.351 s / audio decode 1.833 s / mux 1.747 s / timings total 69.624 s**（≈ Phase-52 warm 55.537 / 1.793 / 1.936，**+1.89 s（+2.7%）屬 phase 噪音**）；**未明 gap（total − decode − audio − mux）= 10.518 s**（Phase-52 warm 的 8.470 s「timings 內 gap」＋ 0.526 s 兩個 load ＋ 1.343 s「stage wall − timings total」；Phase-52 warm 對應 9.781 s「stage-wall-level gap」）→ **10.09 s 的「空間」係真的：decode 以外全部（load+audio+mux+gap+process 起動）合計 14.10 s，其中只有 4.10 s 是實測 decode 以外的具名工作（audio 1.83 + mux 1.75 + load 0.53），其餘 ~10.5 s 係真係 hidden／未具名的 gap**（最可能＝decode() 內的 weight／buffer 準備＋tiled_decode 的 tile loop 同步/H2D/D2H/blend 等，但**本階段冇內部拆解，唔可以講實**）。VRAM peak **6,296 MiB**（同 Phase-52 6,296）、host avail min 24,796 MiB、power peak 253 W、core 57 °C／mem 66 °C、resets 0→0、Oops/OOM/zombies 0→0、owner healthy 3→3、0 事故、0 retry。輸出：mp4 5,429,415 B（sha256 3a4c13da…）、wav 662,444 B（d5bb3569…）、frames_uint8.npy 383,975,552 B（75ce3e6a…）；**parity vs gold：本階段冇 124f gold frames（p8/p9 gold_ref 只有 39f；p11 res8 的 frames 係舊 p11 DiT 的另一條 anchor，同 p82 default latents 不同 → 對佢的 relL2 0.0674/等值率 0.099 只係 cross-anchor 參考，唔係 parity gate）**；「gold parity gate」維持 Phase-50 已達成的 video pixels relL2 0.0387／cos 0.9994（**本階段冇重測 124f gold**）。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 320，Roadmap M1.4）** | (1) 重建 minimal VAE Decode 執行/Profiling tree（或明確 blocker）— 確認 Phase-52 VAE stage 的 path、profiling toggle 是否存在、latent 是否可用；(2) 一個 gated VAE decode baseline/profile run（安全）；(3) 文件/交接；最多一次 GPU run、不 retry、不 commit。 |
| **tree 重建** | `/tmp/xuan-xpu-p83` = `cp -a /tmp/xuan-xpu-p82`（164 MB；p82 未改，md5 不變）；p83 內**冇 VAE libs/scripts**（同 p82 — 只有 p10/DiT lib `build/libp10dit.so` md5 7451dda5…）。**`--stage vae` 唔開 libp10dit.so**：`p11_run.py` 只 import torch + comfy（owner venv／vendor 唯讀），所以**「重建」＝ 確認 + 加 gated runner／snapshot，唔需要 build**（冇 build rc/errors/warnings；冇 ASan preflight — 冇新 C++ 碼可檢）。**由真實 dependency chain 可知「minimal VAE decode tree」＝ vendor ComfyUI `comfy/ldm/minimax/vae.py` + `comfy/sd.py`（owner 唯讀）＋ owner venv torch 2.15.0+xpu；worktree 的 `src/codecs/video_vae`／`xpu-vae-perf-opt` 係另一條（HIP 詞彙）stack，唔係 Phase-52 VAE stage 用嘅。** |
| **latent 來源** | `/tmp/xuan-xpu-p83/runs/p82_default_res8/out/final_latents.pt`（copy 自 p82 tree，**同 p82 Run 1／p81 B2／p75 anchors bit-identical 的 sha256 a211c114…**，14,376,597 B；video `(1,24,37,48,84)` f32 finite absmax 3.975、audio `(1,32,2,207)` f32 finite absmax 2.137）→ 與 Phase-52 VAE 設定一致（37×84×48 latent → 124f 768×1344×3；`--frames 124 --width 1344 --height 768`）。**冇重新生成 DiT。** |
| **profiling 方法（實際）** | (a) 現成 Phase-52 `p11_run.py --stage vae` 的 `timings_vae.json` outer timings：`video_vae_load_s`、`video_vae_decode_s`、`audio_vae_load_s`、`audio_vae_decode_s`、`mux_s`、`total_s`；(b) `p83_run_vae.sh` 的 stage-level wall（t_timeout 前後）＋ 2 s xpu-smi／2 s host MemAvailable sampler ＋ before/after gate snapshot（resets/oops/oom/zombies/healthy/avail/xpu-smi stats/xpu-smi ps/leftover）；(c) `p83_env_snapshot.sh`（env/md5/latents sha256/torch version）。**`R9700_VAE_PROFILE` 冇起作用（見 §4.1）** — 它在 worktree `src/codecs/video_vae/video_vae_gpu.cpp:386`＋`video_vae.hpp:534`（`[Profile] H2D / ViT+Unpatch / D2H / TileBlendCPU / FinalizeCPU`，開啟時更會加 `hipStreamSynchronize`），但該 lib 不在 p83 tree、且 Phase-52 VAE path 唔係佢。**本階段因此「冇」內部 per-stage（conv3d／GN+SiLU／layernorm／reorder／unpatch／tile H2D/D2H／blend／finalize）數字。** |
| **Run 1（唯一 gated GPU run）`p83_vae_default_124f`** | 全部 `P10_VAE_*`／`R9700_VAE_PROFILE` unset（default 路徑＝validated Phase-52 路徑）；`p11_run.py --stage vae --te-dir $R/te_124f --out-dir $RUN/out --latents-pt $R/runs/p82_default_res8/out/final_latents.pt --frames 124 --width 1344 --height 768 --seed 4242`；**rc=0、GATE PASS（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3）、wall 70.96798 s**；timings：**video load 0.175 s、video decode 55.526 s、audio load 0.351 s、audio decode 1.833 s、mux 1.747 s、total 69.624 s**；**gap（total − decode − audio − mux − 2 loads）= 10.518 s**（詳 §3.2）；VRAM peak 6,296 MiB（avg 5,590.4；top3 6,296×3）、host avail min 24,796 MiB（max 29,065）、power peak 253 W（avg 203.4）、core 57 °C／mem 66 °C、util peak 100%（avg 77.8%）、host×37 samples、xpu-smi×32 samples；產出 mp4 5,429,415 B（sha256 3a4c13da…）、wav 662,444 B（d5bb3569…）、frames_uint8.npy 383,975,552 B（75ce3e6a…）、previews ×5（preview_000/031/062/093/123.png）；**0 事故、0 retry、1 個 gated run total**。 |
| **與 Phase 52 對照** | Phase-52 warm01：video decode 55.537、audio 1.793、mux 1.936、loads 0.106+0.069、total 67.736、**stage wall 69.047**（`timings total − (decode+audio+mux) = 8.470 s`＝timings 內 gap；`stage wall − timings total = 1.311 s`）；p11 res8（不同 anchor）：55.372/1.784/1.812、total 67.960、gap 8.993。**p83：decode 55.526（+/- 噪音，−0.011 vs 52-warm＋0.154 vs 11-res8）、audio 1.833、mux 1.747、total 69.624、timings 內 gap 10.518、stage wall 70.968（stage-wall-level gap 11.861 vs 52-warm 9.781）。** 即係 **total 比 52-warm 高 1.89 s（+2.8%）**；**gap 比 52-warm 高 +2.05 s** — 唔係 code 退化（p83 冇改 source、lib 都冇用）→ 係 run-to-run 噪音（Phase-52 同 anchor 的 cold/warm 都有 ±1–2 s 級 variance）。**decode 本身（55.5 s）完全重現 Phase-52。** |
| **10.09 s gap 的分解是否吻合** | Phase-52 的 10.09 s＝與「decode+audio+mux」的差（69.05 − 59.266 = 9.781；或對 55.37+1.78+1.81 = 59.0 的差 = 10.09，係 Phase-52 報告自己列的三個數 vs stage wall 的差）。**本階段實測把它拆開**：外層 timings 有兩個 load（0.175+0.351＝0.526 s）；timings total 以外的 stage wall（0.967→ 1.343 s）＝python/torch 起動＋log＋首輪 comfy import 等；**剩 10.518 s 係真正「未具名」**（唔屬於 decode/audio/mux/loads）。**時間戳檢查（p83_run_vae.sh 有 wall_s 70.968 s；`p11_run.py` 的 timings 冇包以下這段）：video decode 量完之後，`p11_run.py` 做 `fr = (frames.clamp(0,1)*255).round().to(torch.uint8).cpu()`（124×768×1344×3＝383,975,424 個元素，f32→uint8 CPU 轉換）＋ `np.save(frames_uint8.npy)`（383,975,552 B）＋ 5 張 preview PNG——每個都唔在 timer 內；**呢段係 10.5 s gap 的最大候選**（要 Phase84 的內部計時確認）。**呢個同外鄉人 M1.4 的排名（weight load 2–4 s＋per-tile H2D/D2H 1–3 s＋DiT→VAE transition 1–3 s＋獨立 process/oneDNN init 0.5–1.5 s＋primitive JIT 0.5–1 s）在量級上吻合，但本階段只能證實「load 只佔 0.53 s、process 起動 1.34 s」→ 餘下 ~10.5 s 係「decode() 內部」或「pipeline 中未計時段」；要正式歸屬，Phase84 必須做內部 per-stage 拆解（見 §5）。** |
| **gates / health** | before/after gate（gate.log）：resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3、avail 29,082→28,736 MiB、xpu-smi ps nodata=1、leftover p83 python=0、GPU 回 idle 228 MiB（after 快照 avg 63 W/48 °C/54 °C）。收尾（18:24Z／02:24 CST 02:24＋13:29，冇 reboot）：resets 0 / oops 0 / oom 0 / zombies 0 / healthy 3 / GPU idle（stats avg 322、current 415 因快照前一秒 residual，同 p82 型式；先後 02:22 曾為 228） / host avail 29,107 MiB / leftover 0。**0 事故**。 |
| **事故 / 第一次 attempt 的插曲** | 一次 **launch 未執行的小插曲**：Run 1 第一次指令因 `p11_run.py --stage vae` 仍需要 `--te-dir`（argparse `required=True`；`--stage vae` path 根本唔讀它）→ `p11_run.py: error: the following arguments are required: --te-dir`，**rc=2、wall 0.90 s、冇開 GPU handle／冇 torch import／冇 GPU 動作**（gate.log 有 baseline/after 都係 resets 0、GPU idle 228、leftover 0；已檢查）→ 修正 `p83_run_vae.sh` 加 `--te-dir "$R/te_124f"`、刪咗該 run dir（`runs/p83_vae_default_124f` 重新乾淨）、再跑一次即為 Run 1；**唔係 GPU retry**（第一個指令根本冇起到）。 |
| **結論 / 下一步（Phase84+）** | **M1.4 現況：Phase-52 的 VAE stage 在 p83 tree＋p82 latents 上 1 次 gated run 重現（decode 55.526 s、stage wall 70.968 s、VRAM 6,296 MiB、0 事故）。「10.09 s gap」拆成 0.53 s（兩個 load）、1.34 s（stage wall − timings total）＋ **10.52 s 未具名**；decode 以外全部 4.10 s 係具名的 audio+mux+loads。** **Phase84 必須先做內部 profiling**（p11_run.py 層或 vendor-compatible 的 non-invasive hook：因為 vendor 係唯讀，建議 (a) 在 `p11_run.py` 的 vae stage 用不要改 vendor 的 wrapper／torch profiler 做 per-op 統計，或 (b) 喺 `/tmp/xuan-xpu-p84` 的 vendor snapshot（copy）加 env-gated timing，唔動 owner 原檔），然後才做 ndhwc（`P10_VAE_CONV3D_ANY`／對應 vendor 的 format）、dynamic tile 512/768、weight-resident、Audio/Mux overlap；gold parity gate 保持 relL2≤0.0387／cos≥0.9994（video pixels；本階段冇重測，因為冇 124f gold）。 |

---

## 1. 背景 / 本階段目標（item 320）

- Roadmap M1.4（`ROADMAP.md`）：Video VAE Decode 無損快贏 — 先補齊 VAE 細部 Profiling、拆解 3D Conv、GroupNorm+SiLU、reorder、H2D/D2H、load-free gap；之後 oneDNN ndhwc/blocked format、動態大 tile（512/768）、Audio/Mux overlap、weight-resident；目標 VAE stage ≤48–54 s 並保持 gold parity（video relL2 0.0387 / cos 0.9994）。
- 外鄉人 M1.4 靜態分析（`/home/node/.orca/bots/bot-2/M14-VAE-DECODE-NOTES.md`；item 230）：10.09 s gap 最可能＝VAE 權重載入（2–4 s）、196 tiles 逐 tile H2D/D2H/launch（1–3 s）、DiT→VAE 轉場（1–3 s）、獨立 process/oneDNN init/JIT（0.5–1.5 s）；設計包括 conv3d `format_tag::any`／ndhwc、動態 tile 512/768、GN+SiLU fusion、Audio/Mux overlap、weight-resident；**未改源碼、未 B70**。
- 本階段目標：(1) 重建 minimal VAE Decode 執行/Profiling tree（或明確 blocker）— 先找 Phase-52 報告／scripts／patches 了解 VAE stage 原本點 build/run，worktree 找可重用 VAE libs/scripts/patches，先確認輸入 latent（用 /tmp/xuan-xpu-p82 tree 的 final_latents.pt 或 worktree samples），加入/確認 profiling（`R9700_VAE_PROFILE=1` 是否已存在於 worktree 的 `video_vae_gpu.cpp`／harness），build native（記錄 rc/errors/warnings/md5），可先 ASan --no-gpu preflight/smoke（如可行）；(2) 一次 gated VAE decode baseline/profile run（安全）— 先檢查 B70 baseline，只跑一次；如果免費/快速可核對 video output parity vs gold sample（PSNR/relL2/cos/finite）；本階段最多一次 GPU run、不 retry；(3) 更新 `XPU_PORT_PHASE83.md`／`xpu/phase83/patches/`／`samples/p83_vae_profile/`；不 commit。

---

## 2. 設定

### 2.1 Phase-52 VAE stage 的實際路徑（本階段重新確認）

- `xpu/phase11/p11_run.py`（md5 5e63083b…，同 p82）的 `run_vae_stage(args, t_total0)`（line 168）：`torch.load(final_latents.pt, map_location="cpu", weights_only=False)` → `sys.path.insert(0, VENDOR)`（`/home/imbelliz/h3-intel/vendor/ComfyUI`）→ `import comfy.sd, comfy.utils, comfy.model_management` → `comfy.utils.load_torch_file(VIDEO_VAE, safe_load=True, return_metadata=True)` → `comfy.sd.VAE(sd=vsd, metadata=vmd, device=mm.vae_device(), dtype=torch.bfloat16)` → `vvae.decode(x_v.to(device=..., dtype=torch.float32))` → 同樣 audio VAE（fp32）→ av（PyAV）h264 crf20/preset fast + AAC 32 kHz → timings_vae.json。
- `VENDOR` 的 `comfy/sd.py:1339 decode()`：`memory_used_decode` → `load_models_gpu([patcher], memory_required, force_full_load)` → `batch_number = int(free_memory / memory_used)` → `preallocated output`（`comfy_has_chunked_io=True`）→ `self.first_stage_model.decode(samples, output_buffer=…)` → on OOM fallback to tiled（`decode_tiled_3d` 等）。
- `comfy/ldm/minimax/vae.py`（vendor，1033 行）：`MiniMaxH3VideoVAE.decode(z, output_buffer)`（line 990）→ `z*std+mean` → `decode_temporal`（line 900：`_decode_temporal_chunks`、`pad_tokens`、`_adaptive_decode(clip_z)` → `tiled_decode`（line 812）→ `split_tiles`→`_decode_tile_row`→`_decode_pixels`→`ViT3DDecoder.forward`）→ per-chunk `_finalize_pixels` → blend/write 到 canvas。
  - `vae_ratio=16`、`vae_ratio_t=4`、`tokens_chunk_size=ceil(17/4)=5`、`token_drop=3`、`token_overlap=2`、`frame_overlap=…`、`clip_length=17`；`tile_size=256`、`tile_overlap_min=64`。
  - 對 124f／1344×768（latent t=37,h=48,w=84）：temporal chunks = 7、spatial tiles/chunk = 7×4=28 → **196 tiles**（同 Phase-29 §45–46 的 196 tiles、每 tile seq=7·16·16+4+1=**1797**）。
  - **decode 內部沒有 env-gated profiling**（vendor tree grep `R9700`/`VAE_PROFILE`/`xpu` 無 match）；`tiled_decode`/`_decode_tile_row` 每 tile 呼叫 `torch.cat(group).chunk`、`next(tiles)`、blend、`canvas.copy_`、`_finalize_pixels` 等 Python 層 loop（~196 tiles＋7 chunks）。
- Phase-52 報告（`XPU_PORT_PHASE52.md`）的「VAE stage wall 69.047 s」＝整個 `--stage vae` process 的 wall（runner `run_port_cell.sh` 量）；`timings_vae.json total_s 67.736 s`（同 §2.2 的 p52 warm01 值）。
- **worktree 的 `src/codecs/video_vae/`（video_vae_gpu.cpp/hpp、video_vae.hpp…）與 `xpu/phase40/work/xpu-vae-perf-opt/`**：是另一條 HIP 詞彙 stack（`r9700::video_vae`、`hipStreamSynchronize`、`stage_video_vae_decoder_gpu`、`format_tag::ncdhw`…），Phase-29 的 standalone fast path（274.85 s／196 tiles／1.40 s per tile）就係佢；**唔係 Phase-52 的 55.37 s path**（Phase-52 用 vendor ComfyUI Python path；Phase-29 的 274.85 s vs Phase-52 的 55.37 s 相差 5×）。`R9700_VAE_PROFILE` 只在這個 lib（`video_vae_gpu.cpp:386`、`video_vae.hpp:534`）→ 對 Phase-52 path 冇效。

### 2.2 p52 / p11 的 reference 數字（唯讀 sample，未重跑）

- `samples/p52_omni_bench/results/port/out_port_res8_port_warm01/timings_vae.json`：video load 0.10600686、video decode 55.53715444、audio load 0.06898093、audio decode 1.79265070、mux 1.93594694、total 67.73581791（run json `vae_stage_wall_s` 69.047、`vae_stage_total_s` 67.73581790924072、rc_vae 0）。
- `samples/p11_1344x768_124f/res8/timings_vae.json`（舊 p11 res8 anchor；latents sha b6dc3a79… ≠ p82 a211c114…）：video load 0.100764、video decode 55.371700、audio load 0.067699、audio decode 1.783766、mux 1.811783、total 67.960363。
- Phase-52 報告正文（§3.1、§0）：warm VAE stage 69.047 s（55.537/1.793/1.936）、cold 71.205 s（55.540/1.806/1.992）；並列 10.09 s 未明 gap（69.05 − (55.37+1.78+1.81)）＝ M1.4 roadmap 的數字。**注意：10.09 係用 Phase-52 報告三個數的約數（55.37/1.78/1.81）計；用 warm01 的 unrounded timings 計係 69.047 − (55.537+1.793+1.936) = 9.781 s；用 timings_vae total 計係 67.736 − 59.266 = 8.470 s（差 1.311 s 係 stage wall 之外）。對齊時要講清楚邊個定義。**

### 2.3 `/tmp/xuan-xpu-p83` 內容（B70）

- `cp -a /tmp/xuan-xpu-p82 /tmp/xuan-xpu-p83`（164 MB）；p82 未改（`runs/` 仍然係 p82 的 8 個 run 目錄＋`runs_p75_anchor/`；md5 對過無變）。
- p83 內新增／覆寫：
  - `p83_run_vae.sh`（md5 **e19ee0e8b57f09296e9fbb6d6fec3bff**）：gated runner（baseline clean→monitors→timeout→gate；見 §2.6）。
  - `p83_env_snapshot.sh`（md5 見下）：env/md5/latents 快照。
  - `p83_pre/`：p82 health baseline 等 staging（唯讀參考）。
  - `runs/p83_vae_default_124f/`（唯一新 run）：`out/`（frames_uint8.npy、preview_000/031/062/093/123.png、timings_vae.json、xuan_p83_p83_vae_default_124f.mp4、xuan_p83_p83_vae_default_124f.wav、sha256sums.txt、sizes.txt）、`run.log`、`gate.log`、`env_snapshot.txt`、`mon.log`（135,655 B）、`host_mem.log`、`mon_summary.json`、`rc.txt`、`wall.txt`。
  - `p83_run_vae_console.out`：runner console 輸出（GATE PASS 行）。
- **冇改任何 source（`src/`、`work/xpu/phase11/p11_run.py`、`work/xpu/phase8/p8_run.py`、`work/xpu/phase6/p6_layout.py` 全部 md5 不變、同 p82/p81）**；**冇 build**（所以冇 build rc/errors/warnings/md5；`build/libp10dit.so` md5 7451dda5… 不變且 `--stage vae` 唔 load 佢）；**冇 ASan**（冇新 C++ 碼）。
- 新 run 用 `runs/p83_*`；`runs/p82_default_res8/out/final_latents.pt` 作 `--latents-pt`（唯讀，唔重寫；run 完 sha 不變）。`te_124f/` 照用（唔影響 vae stage）。

### 2.4 default 改動（source diff）

- **本階段冇任何 source／kernel／lib patch**。`xpu/phase83/patches/` 只有 `p83_NOTES_no_source_change.md`（md5 見 §5）＋從 samples 複製的 scripts（見 §5）。**M1.4 的 bot-2 係 staged patch（read-only，喺 `/home/node/.orca/bots/bot-2/m14_patch/`，唔喺 worktree、未 apply／未 compile／未 run）**：`m14_vae_decode_combined.patch`、`m14_vae_perf_opt_{cpp,hpp}.patch`、`m14_video_vae_gpu_cpp.patch`、`m14_p11_run_py.patch` — 它們針對 `vae_perf_opt.{cpp,hpp}`（`use_conv3d_any` → `format_tag::any`）、`video_vae_gpu.cpp`（`P10_VAE_TILE_SIZE` 512/768 + 28 GiB fail-closed）、`p11_run.py`（`os.environ.setdefault("P10_VAE_*","0")`）— **係 HIP 詞彙 `src/codecs/video_vae`／`xpu-vae-perf-opt` stack，唔係 Phase-52 vendor-ComfyUI path 用的 `p11_run.py`**，Phase83 冇 apply（如要用在 Phase84 要另外接線，見 §5）。

### 2.5 latent 預檢（CPU-only，B70 owner venv 唯讀）

```
/tmp/xuan-xpu-p83/runs/p82_default_res8/out/final_latents.pt  14,376,597 B  sha256 a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0
keys ['video_latent','audio_latent']  video (1,24,37,48,84) float32 finite=True absmax 3.9745
                                       audio (1,32,2,207) float32 finite=True absmax 2.1369
```
（= p82 Run 1／p81 B2／p75 anchors；與 Phase-52 VAE 設定 37×84×48 latent → 124f 768×1344×3 一致。）

### 2.6 runner（`p83_run_vae.sh`）與 env

- `p83_run_vae.sh`（cwd `/tmp/xuan-xpu-p83`；`bash ./p83_run_vae.sh <tag> <timeout_s>`；R=/tmp/xuan-xpu-p83）：baseline 先 snap（resets/oops/oom/zombies 必須 0，否則 exit 4 唔跑）→ 2 s xpu-smi sampler ＋ 2 s host MemAvailable sampler → env_snapshot（tag/timeout、`P11_ATTN_MICRO*`／`P10_VSCALE`／`P10_VAE_*`／`R9700_VAE_PROFILE`、lib md5、src md5、latents sha256、torch、icpx）→ `cd $R/work; PYTHONUNBUFFERED=1` → `timeout -k 45 --signal=INT 900 /home/imbelliz/h3-intel/.venv-xpu/bin/python xpu/phase11/p11_run.py --stage vae --te-dir "$R/te_124f" --out-dir "$RUN/out" --latents-pt "$R/runs/p82_default_res8/out/final_latents.pt" --frames 124 --width 1344 --height 768 --seed 4242 --name "xuan_p83_$TAG"` → after snap → gate 檢查（resets/oops/oom/zombies 不變、rc=0、run.log 有「vae timings:」行、out 有 .mp4）→ PASS/FAIL（FAIL 不 retry）。
- 實際指令（唯一一次跑的 gated run）：
  `cd /tmp/xuan-xpu-p83 && env -u R9700_VAE_PROFILE -u P10_VAE_TILE_SIZE -u P10_VAE_CONV3D_ANY -u P10_VAE_WEIGHT_RESIDENT -u P10_VAE_OVERLAP_AUDIO_MUX bash ./p83_run_vae.sh p83_vae_default_124f 900`
  （第一次 attempt 因少 `--te-dir` 即時 rc=2／wall 0.90 s／冇 GPU 動作；修正後上面就是 Run 1，見 §0 事故。）
- env_snapshot（實際）：`tag=p83_vae_default_124f timeout=900`、`P11_ATTN_MICRO*=unset`、`P10_VSCALE=unset`、`P10_VAE_TILE_SIZE/CONV3D_ANY/WEIGHT_RESIDENT/OVERLAP_AUDIO_MUX` 全 `<unset>`、`R9700_VAE_PROFILE=<unset>`、lib md5 7451dda5…（`/tmp/xuan-xpu-p83/build/libp10dit.so`）、src md5 p11 5e63083b／p8 524e57e2／p6 b1218f16、latents sha256 a211c114…、torch 2.15.0+xpu。
- run.log（實際）：
  ```
  [orch] vae stage: latents (1, 24, 37, 48, 84) / (1, 32, 2, 207) from /tmp/xuan-xpu-p83/runs/p82_default_res8/out/final_latents.pt finite=True/True
  [orch] loading video VAE (int8 convrot, ComfyUI decoder on xpu) ...
  [orch] video VAE loaded 0.2s
  [orch] video decoded 55.5s shape=(1, 124, 768, 1344, 3) range=[0.000,1.000]
  [orch] loading audio VAE (fp32, ComfyUI) ...
  [orch] audio decoded 1.8s shape=(1, 165600, 2)
  [orch] wrote /tmp/xuan-xpu-p83/runs/p83_vae_default_124f/out/xuan_p83_p83_vae_default_124f.mp4 (5.43 MB) in total 69.6s
  [orch] vae timings: {"vae_stage": true, "video_vae_load_s": 0.1752023696899414, "video_vae_decode_s": 55.526023626327515, "audio_vae_load_s": 0.3511171340942383, "audio_vae_decode_s": 1.8332552909851074, "mux_s": 1.747337818145752, "total_s": 69.62448978424072}
  ```
- gate.log：baseline（18:20:37Z；resets 0／oops 0／oom 0／zombies 0／healthy 3／avail 29,082 MiB／GPU util 0／power 58 W／core 42 °C／mem 42 °C／GPU mem 415 MiB（前次 residual）／xpu-smi ps nodata=1／leftover 0）；after（18:21:50Z；同上但 avail 28,736、GPU util 0、power avg 63 W、core 48 °C、mem 54 °C、GPU mem 228）＋ `RESET_BEFORE=0 RESET_AFTER=0`／`OOPS…0`／`OOM…0`／`ZOMBIES…0`。

---

## 3. 結果

### 3.1 全部 GPU runs（本階段 1 個 gated run）

| # | tag | env | rc | wall | video load / decode | audio load / decode | mux | timings total | gap （total−decode−audio−mux−loads） | VRAM peak | host avail min | power peak | temp core/mem | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Run 1** | `p83_vae_default_124f` | 全 unset（default = validated Phase-52 路徑） | **0** | **70.96798 s** | 0.175 / **55.526 s** | 0.351 / 1.833 s | 1.747 s | **69.624 s** | **10.518 s** | **6,296 MiB** | 24,796 MiB | 253 W | 57 / 66 °C | **PASS**（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3） |

- 冇其他 GPU run（冇 smoke、冇 ASan、冇多次）；第一次 attempt（argparse、rc=2／0.90 s、冇 GPU 動作）唔計。
- 產出（B70 `/tmp/xuan-xpu-p83/runs/p83_vae_default_124f/out/`；samples 只 copy 細檔，frames/mp4/wav 留 B70）：mp4 5,429,415 B sha256 3a4c13da…／md5 ae04d533…；wav 662,444 B sha256 d5bb3569…／md5 869d1ee4…（wave 2 ch/32000 Hz/165,600 frames = 5.175 s）；frames_uint8.npy 383,975,552 B sha256 75ce3e6a…、shape `(124, 768, 1344, 3)` uint8（header 同 p11 res8 的 `(124,768,1344,3)`）；preview ×5；video shape `(1,124,768,1344,3)` range `[0.000,1.000]`；audio `(1,165600,2)`。

### 3.2 gap 分解（本階段可量到的最大粒度）

| 項目 | p83 Run 1 | Phase-52 warm01 | 差 |
|---|---:|---:|---:|
| video VAE load | 0.175 s | 0.106 s | +0.069 |
| video decode | 55.526 s | 55.537 s | −0.011 |
| audio VAE load | 0.351 s | 0.069 s | +0.282 |
| audio decode | 1.833 s | 1.793 s | +0.040 |
| mux | 1.747 s | 1.936 s | −0.189 |
| **timings_vae total_s** | **69.624 s** | **67.736 s** | **+1.889** |
| 「timings 內 gap」= total − (decode+audio+mux+loads) | **10.518 s** | **8.470 s** | +2.048 |
| 「stage-wall-level gap」= stage wall − (decode+audio+mux) | **11.861 s**（70.968 − 59.106） | **9.781 s**（69.047 − 59.266） | +2.080 |
| stage wall − timings total（process 起動／import／log／尾段） | **1.343 s** | **1.311 s** | +0.032 |
| stage wall（runner 量） | **70.968 s** | 69.047 s | +1.921 |

- **decode 以外全部**（p83）：decode 55.526 → stage wall 70.968 的 15.442 s ＝ audio load 0.351 ＋ audio decode 1.833 ＋ mux 1.747（= 3.931）＋ video load 0.175 ＋ **未具名 11.34 s**（總 gap 11.861 − 0.526 loads）。**「10.09 s 未明 gap」的量級重現（本 run 11.34 s、Phase-52 9.78 s）；Phase-52 報告的 10.09 係另一個定義（approx. 3 個數 vs 69.05）。**
- **本階段能證實的**：load 只佔 0.5 s（唔係 2–4 s！）；process 起動只 1.34 s；**其餘 ~10.5–11.3 s 係 decode() 之內（vendor ComfyUI Python：`memory_used_decode` 估算、`load_models_gpu`、`torch.empty` preallocate（124×768×1344×3 f32＝~1.53 GB，output_buffer）、`decode_temporal`／`tiled_decode` 的 196-tile loop、blend、`_finalize_pixels`、D2H/copy、每個 chunk 的 `torch.cat`/`chunk`/`next` 等）或 pipeline 中未計時段**；**唔可以從本階段判斷係邊一項**（要內部 per-stage timing，見 §4.2/§5）。
- **外鄉人 M1.4 的排名 vs 本階段**：weight load 2–4 s → **實測 load 只 0.526 s（唔支持）**；DiT→VAE transition 1–3 s → 本階段係**分 process** 的 `--stage vae`（冇 DiT；「transition」＝ process 起動 1.34 s，部分吻合）；process/oneDNN init/JIT 0.5–1 s → **部份吻合**（1.34 s process 起動＋未知 JIT）；per-tile H2D/D2H/launch 1–3 s → **未拆**（餘下的 ~10.5 s 主要係此屬或 decode 內 Python overhead）；**結論：10.09 s 量級吻合，但「weight load 2–4 s」的假設被本階段否定，其餘要 Phase84 的內部 profiling。**

### 3.3 輸出／parity（本階段可做的免費檢查）

- finite：frames range `[0.000,1.000]`、shape (1,124,768,1344,3)（log）；audio shape (1,165600,2)；Wave 2 ch 32 kHz 165,600 frames。**冇 NaN/Inf（log range；frames_uint8 為 uint8 滿域 0..255）**。
- **p83 frames vs p11 res8 frames**（舊 p11 的不同的 DiT anchor，sha b6dc3a79… ≠ a211c114…；**唔係 parity gate**）：B70 上以 numpy 逐 chunk 計 → **relL2 0.06745、maxabs 0.4784（uint8 單位／255 前）、equal byte frac 0.0990**；即係不同 anchor 的 DiT latent 差主導（p11 res8 的 latents b6dc3a79 與 p82 a211c114 係不同 run/不同 step 計數）→ **只可作 cross-anchor 的參考，唔可比 0.0387 的 gold parity**。
- **124f 的 gold frames 唔存在於 samples**（samples/p8_fl2va/gold_ref、samples/p9_ref2va/gold_ref 只有 39f 512×768）；p15 的 124f 1344×768 gold 係 Phase-15 自己 spawn 的 CPU gold（`samples/p15_vae_decode/parity_summary.json`：video_decode full 124f 1344×768 relL2 0.0002321 / maxabs 0.001922 / finite；係 p15 的 lib＋p15 的輸入，同本階段 p83 的輸出唔同輸入）——**所以本階段冇可以即時 compare 的 124f gold**；**本階段冇重跑 gold，124f gold video parity（relL2 0.0387／cos 0.9994，Phase-50 已達成）無新證據、亦無退化證據**（source 冇改、path 相同、decode 55.527 同 Phase-52 相同）。如要 124f gold：需要另一次 CPU gold（很慢，p15 記錄 ~45 min）或既有 gold dump（唔在 samples）；列 §4。
- mp4 5.43 MB ≈ p11 res8 5.56 MB／Phase-52 的 5.43 MB（mux 設定相同：h264 crf20/preset fast、AAC 32 kHz）；wav 662,444 B（只作 size 參考，無同類 wav 對照）。

### 3.4 gates / 健康

- gate.log 有 baseline／after snapshot：engine_resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3、avail 29,082→28,736 MiB、uptime 02:20:38→02:21:50（13:26→13:27，冇 reboot）、xpu-smi stats before util 0／58 W／42 °C／42 °C／mem 415 MiB（前次 residual）、after util 0／63 W／48 °C／54 °C／mem 228 MiB、xpu-smi ps nodata=1、leftover p83 python=0；**GATE PASS**。
- 收尾最終快照（18:34Z／02:34 CST，up 13:40，冇 reboot）：resets 0 / oops 0 / oom 0 / zombies 0 / healthy 3 / util 0 / power 58 W / core 42 °C / mem 42 °C / GPU mem avg 228 MiB（idle）/ host avail 29,106 MiB / leftover 0 / xpu-smi ps nodata=1（`samples/p83_vae_profile/logs/p83_health_final.out`）。
- 收尾（18:24Z／02:24 CST，up 13:29，冇 reboot）：resets 0 / oops 0 / oom 0 / zombies 0 / healthy 3 / util 0 / power avg 58 W / core 43 °C / mem 44 °C / GPU mem avg 322（current 415，同 p82 型式係 after snapshot 前的 residual；先後 02:22 為 avg 228） / host avail 29,107 MiB / leftover 0。**0 事故、0 retry、0 segfault/timeout/reset/Oops/OOM/SSH hang。**
- 安全：單 process（p11_run.py 一個 process，冇 p10 handle）；timeout 900 s INT＋45 s grace（實際 wall 70.97 s）；單一 xpu-smi 2 s sampler＋2 s host MemAvailable sampler（32／37 samples）；VRAM <28 GiB 全程（max 6,296）；host RAM headroom（avail min 24,796）；owner／系統／容器 冇改；冇開任何 P10_VAE_* 或 R9700_VAE_PROFILE。

---

## 4. 限制 / 注意

1. **`R9700_VAE_PROFILE` 不在這條 path**：worktree `video_vae_gpu.cpp:386`／`video_vae.hpp:534` 有 `const bool prof = std::getenv("R9700_VAE_PROFILE") != nullptr;`，只在 **`src/codecs/video_vae`（HIP 詞彙 `r9700::video_vae`，`hipStreamSynchronize`、`H2D/ViT+Unpatch/D2H/TileBlendCPU/FinalizeCPU`）**；p82/p83 tree 冇這個 lib（冇 VAE libs/scripts），vendor ComfyUI 亦冇 `R9700`/`VAE_PROFILE` grep match；**所以本階段不能提供 per-stage（3D Conv／GN+SiLU／layernorm／reorder／unpatch／D2H／blend／finalize）拆解** — 只有 outer timings＋gap 總量。要內部拆解：不要改 read-only owner vendor／owner venv；可行路線：(a) `p11_run.py` 的 vae stage 外層用 torch profiler／`TorchDispatchMode`（要 `--stage vae` 專用的選項，唔影響 validated path，default off）統計 vendor VAE 內各 op（conv3d、group_norm、silu、matmul、layer_norm、cat/copy 等）的 device time；或 (b) 由 vendor 的 `comfy/ldm/minimax/vae.py` 做 read-only copy 到 `/tmp/xuan-xpu-p84/vendor_snapshot`，加 env-gated（default off）計時（唔動 owner 原檔），再以同一 lib 跑一次；或 (c) 用 `xpu-smi`/L0 trace 但唔係 per-op。**注意 (b) 要先 build 一個「vendor-snapshot VAE tree」並確認同 vendor 等價（hash/parity）**。
2. **p83 tree 係 p82 的 cp（冇 VAE lib build）**：Phase-52 的 55.37 s 係 vendor ComfyUI Python path，唔係 worktree `src/codecs/video_vae`／`xpu-vae-perf-opt`（HIP 詞彙 lib，Phase-29 嘅 standalone 274.85 s／1.40 s per tile）。`p83_run_vae.sh` 冇嚟自 worktree 的 VAE lib；**如果 Phase84 要 build native VAE path，需要先確認要 build 邊一棵（vendor-compatible C++/SYCL 的 decoder 映射 vs 舊 HIP-vocab lib），否則會重複 Phase-29 的錯位**。
3. **10.09 s 的定義**：Phase-52 報告的 10.09 係用三個約數 vs 69.05（一致）；本階段用精確 timings：timings 內 gap 10.518 s、stage-wall-level gap 11.861 s、stage wall − timings total 1.343 s；vs Phase-52 warm01 對應 8.470／9.781／1.311 → **任務間 variance 約 ±1–2 s**（p83 單次 run，唔足以講 repeatability；Phase-52 warm/cold 亦有 diff）。10.05–11.3 s 都係「同一個 10.09 s gap 的 family」。**唔好拿 p83 的 10.518 當「比 Phase-52 高 +2 s」的退化**（source 冇改）。Phase-84 應同時量 2 次（或做 internal breakdown）先講得實。
4. **p83 的 gap 裏面有冇 mux/audio 之外的 work**：vendor `decode()` 內部（見 §2.1）係計入 `video_vae_decode_s`（55.526），**所以 gap 係 decode 之外、stage wall 之內的東西**：即（runner→p11_run.py 起動＋import torch/comfy＝1.34 s）＋（video load 0.175、audio load 0.351）＋（`torch.load` latents 讀取、`np.save(frames_uint8.npy)` 383,975,552 B、preview PNG×5 寫檔、`torch.clamp/round/uint8/cpu` 的 frames 轉換（124f×768×1344×3 = 383,975,552 個元素×f32→uint8）——**呢啲係 timings 之外的 p11_run.py 工作，但唔係「未明」**：`np.save` 的 384 MB 寫檔、`.round().to(torch.uint8).cpu()`、5 張 PNG 等應該係 10.5 s 的暫大部分！（p11_run.py 的 timings 只有 video load／decode、audio load／decode、mux、total_s；`frames.clamp(0,1)*255).round().to(torch.uint8).cpu()`＋`np.save`＋preview 係喺 `video_vae_decode_s` 量完之後、audio VAE load 之前，無 timer！**10.5 s 好可能係 frames 的 CPU 轉換 + np.save（384 MB）+ previews（散布在 timings 之外）**。）**更正：呢個要先做 Phase84 的內部計時確認，唔可以當結論**（我地只可以講：p11_run.py 的 timings 冇包呢段，且呢段係 10.5 s 的候選）。**（見 §5 Phase84 的 step 1）**
5. **parity**：本階段冇 124f gold frames；冇重跑 gold（CPU 45 min 或更久）；p83 frames 係 default path（source 冇改、decode 55.526 s 同 Phase-52 一致）→ 對 Phase-50 的 gold parity（video pixels relL2 0.0387／cos 0.9994）**唔提供新證據，亦唔改動**；對 p11 res8 frames 的 relL2 0.0674 係跨 anchor（唔同 latents）→ 唔係 parity gate。Phase-84 如要 gold gate：要一個 124f gold dump（例如 vendor CPU/XPU gold 已有？— 需查 Phase-15/19 的 gold_probe 輸出是否在 samples 外）或沿用 Phase-50 的 gold parity 程序。
6. **第一次 attempt 的插曲**：p11_run.py 的 argparse 有 `--te-dir required=True` 但 `--stage vae` path 唔讀它；runner 第一次少了它 → rc=2（argparse error）即時退出、wall 0.90 s、冇 GPU 動作（gate.log baseline/after 都是 resets 0／GPU idle 228（before 415 residual）／no leftover）。修正 runner（加 `--te-dir "$R/te_124f"`）＋刪該 run dir → Run 1（上面結果）。**唔係 GPU retry。**
7. **B70 health**：全程 resets 0→0、Oops 0→0、OOM 0→0、zombies 0→0、healthy 3→3、xpu-smi ps nodata=1；GPU 回 idle；owner containers 全部 healthy；冇改 owner／`~/h3-intel`／系統套件／模型；B70 保持開機（uptime 13:29、冇 reboot）。`/tmp/xuan-xpu-p83` 保留；p82/p81/p75… 未改。
8. **冇 build / 冇 ASan**：因為冇 source change、冇新 C++ 碼（p83 tree 冇 VAE lib）。`build/libp10dit.so` md5 7451dda5… 不變（`--stage vae` 唔 load）。**若 Phase84 做 C++ VAE lib，才要補 build rc/log/md5 同 ASan --no-gpu preflight。**
9. **`te_124f` 只是為滿足 argparse**：`--stage vae` 唔讀 TE（run.log 冇 TE 行），但 `--te-dir` 仍要存在。
10. **M1.4 的 bot-2 staged patch 未 apply**（read-only，唔喺 worktree）：`/home/node/.orca/bots/bot-2/m14_patch/patches/*`（`m14_vae_decode_combined.patch`、`m14_vae_perf_opt_cpp/hpp.patch`、`m14_video_vae_gpu_cpp.patch`、`m14_p11_run_py.patch`）— 佢哋針對 HIP-vocab `vae_perf_opt`／`video_vae_gpu.cpp`＋`p11_run.py setdefault`，唔係 Phase-52 vendor path。**Phase-84 要重新設計它們到正確 path（vendor-compatible 或新 lib），否則白做。** 本階段沒有 apply、沒有 compile、沒有 run 它們。
11. **`every/`（worktree 未追蹤）** 與本階段無關，未動。**未 commit。**

---

## 5. 檔案 / 交接

- `XPU_PORT_PHASE83.md`（本檔）。
- `xpu/phase83/patches/p83_NOTES_no_source_change.md`（md5 e08039d5…）：本階段冇 source diff；記 p83 tree 內容、md5、profiling knobs（`R9700_VAE_PROFILE` 只在 HIP-vocab lib）、bot-2 M1.4 patch 位置（未 apply）。另 `xpu/phase83/patches/README.md`、`p83_run_vae.sh`（md5 e19ee0e8…）、`p83_env_snapshot.sh`、`p82_mon_summ.py`（同 samples 的 copy）。
- `samples/p83_vae_profile/`：
  - `README.md`；`scripts/p83_run_vae.sh`（md5 e19ee0e8…）、`p83_env_snapshot.sh`、`p82_mon_summ.py`；
  - `runs/p83_vae_default_124f/`：`run.log`、`gate.log`、`env_snapshot.txt`、`mon.log`（135,655 B，xpu-smi 2 s sampler）、`host_mem.log`（37 samples）、`mon_summary.json`（見下）、`rc.txt`、`wall.txt`、`out/timings_vae.json`、`out/sha256sums.txt`、`out/sizes.txt`；
  - `logs/`：`p83_health_baseline.out`、`p83_run_vae_console.out`、`p52_warm01_timings_vae.reference.json`、`p11_res8_timings_vae.reference.json`；`logs/first_attempt_argfail/README.md`（第一次 attempt 冇留檔，只有此說明；記錄於報告 §0／§4.6）。
  - 大檔（frames_uint8.npy 383,975,552 B、mp4 5,429,415 B、wav 662,444 B、preview×5）留 B70 `/tmp/xuan-xpu-p83/runs/p83_vae_default_124f/out/`（唔入 samples，避免 384 MB 進 git tree）。
- `mon_summary.json`：raw_samples 32、power_peak 253 W／avg 203.4、vram_peak 6,296 MiB（top3 6,296×3）／avg 5,590.4、temp_core_peak 57／mem 66 °C、util_peak 100%／avg 77.8%、host_avail_min 24,796／max 29,065、host_samples 37。
- B70 `/tmp/xuan-xpu-p83` 保留（tree 164 MB＋runs/p83_vae_default_124f 的 397 MB 級 out）；`/tmp/xuan-xpu-p82`、`/tmp/xuan-xpu-p81`、`/tmp/xuan-xpu-p75`… 保留未改；`/tmp/p83_frames_uint8.npy`、`/tmp/p11_res8_frames_uint8.npy`（B70，臨時用於 numpy 比較）已 `rm`。
- **Phase-84 建議（M1.4 真正的 profiling + 優化，次序）：**
  1. **先做內部 profiling（唔改 vendor 原檔）**：(a) 在 `p11_run.py --stage vae` 加一個 env-gated（default off）的 `TorchDispatchMode`／`torch.profiler` per-op 統計（或 `time.perf_counter` 包住 frames→uint8→np.save→previews 段；以及 audio/mux 時間）→ 直接在 p83 tree 跑 **一次** gated run（同一 latents、`--stage vae`）就可以拆出：decode 內 conv3d/group_norm/silu/matmul/layer_norm/copy/cat/linear、以及 decode 外的 frames 轉換／np.save／previews（**這可能是 10.5 s gap 的大頭**）；(b) 如需 vendor 內部 timing：做 vendor-compatible 的 non-invasive 版本（copy `comfy/ldm/minimax/vae.py` 到一個 `/tmp/xuan-xpu-p84/vendor_patch`，env-gated `R9700_VAE_PROFILE=1` timing 包 `tiled_decode` 的 tile loop、`_decode_tile_row`、`_decode_pixels`、blend、finalize），並用 hash 確認同 vendor 原檔等價；**唔好改 `/home/imbelliz/h3-intel/vendor/ComfyUI` 原檔**。
  2. **據 profiling 結果排序可省空間**（預期）：(i) decode 外的 frames→uint8→np.save/previews 10.5 s gap（**如果有**，用 5–10 行 python 改：不要 `.round().to(torch.uint8).cpu()` 的額外 copy？或 `np.save` 唔用 `.numpy()` 的 384 MB 拷貝；或者延後 previews（只做 5 張）；可以即時省大頭）；(ii) **Audio/Mux overlap**（audio decode 1.83 s＋mux 1.75 s 同 video decode 的 tail 重疊；但 mux 係最後才寫，要 frames 完成，可先做 audio decode 同 video decode 尾段 overlap；順序化單 process 內可行）；(iii) **dynamic tile 512/768**（vendor `tiled_decode` 的 `tile_size`/`tile_overlap_min`：現時 tile 256px overlap 64 → 124f 196 tiles；512px 會少 tiles、overlap 比例下降，但 VRAM 升（現時 peak 6.3 GiB；512/768 需重新 estimate），要用 one-off run 量時間 + VRAM + parity）；(iv) **weight-resident**（本階段量到 load 只 0.5 s → 收益不大，優先度低）；(v) **ndhwc/format_tag::any**（只有當 decode 內係 oneDNN conv3d 主導；vendor ComfyUI 用 torch-xpu conv3d，唔見 oneDNN format_tag 控制；可能要做 C++/SYCL conv3d 快路才有用，需先量 decode 內 conv3d 佔比）。
  3. **Parity gate**：先確保有 124f gold reference（現有 Phase-50 的 video pixels relL2 0.0387／cos 0.9994；或重做一次 gold dump 存 samples），然後每個 toggle 一個 gated run（一次一個 toggle、default off、失敗即回 fallback、no retry）；VRAM<28 GiB、host RAM headroom、resets 0→0、Oops/OOM/zombies 0→0、timeout 900 s INT＋45 s grace；任何 crash/timeout 停手。
  4. **唔好重複 Phase-29 的錯位**：如果要做 `src/codecs/video_vae`／`xpu-vae-perf-opt` 的 C++ 快路，首先確認佢同 Phase-52 的 vendor path 係兩個不同的 lib（time 274.85 s vs 55.37 s），要另立 milestone 目標（唔係 M1.4 的 55.37→48 s）；M1.4 的 55.37 s path 的優化首先在 vendor-compatible path 做。
  5. 可選：extend p83 runner 記 `p11_run.py --stage vae` 的 phases 由外到內（例如 `torch.load`、video load、decode、frames 轉換、np.save、previews、audio load、audio decode、mux）— 呢啲可全在 `p11_run.py`（worktree 的 copy 在 p84 tree）加、env-gated default off；唔使改 vendor。**下一步先行呢個（最平、最能答 10.5 s gap）。**

---

## 6. 附錄：對照/引用

- Phase-52 的 VAE stage 定義：`XPU_PORT_PHASE52.md` §3.1（port warm 69.047 s：55.537／1.793／1.936；cold 71.205：55.540／1.806／1.992）、`samples/p52_omni_bench/results/port/run_port_res8_port_warm01.json`（vae_stage_wall_s 69.047、vae_stage_total_s 67.73581790924072）。
- Phase-11（舊 anchor）`samples/p11_1344x768_124f/res8/timings_vae.json`（55.3717／1.7838／1.8118／67.9604；latents sha b6dc3a79…，**唔同** p82 a211c114…）。
- Phase-29 standalone fast path：`XPU_PORT_PHASE29.md`（274.85 s、196 tiles、1.40 s/tile、seq 1797、VRAM ~17.6 GiB；HIP-vocab lib）。
- Phase-15/37 gold parity（video VAE decode relL2 2.32e-4 / 2.25e-4 vs gold；非 Phase-52 path）：`samples/p15_vae_decode/parity_summary.json`（124f 1344×768 full decode relL2 0.0002321、maxabs 0.001922、finite）、`samples/p37_vae_decoder_parity/parity_matrix.json`（fast vs gold 2.4e-3 級；base vs gold 2.3e-4 級）。
- Phase-50 gold parity（video pixels relL2 0.0387／cos 0.9994）：`XPU_PORT_PHASE50.md`（end-to-end，非 VAE 單項；**本階段冇重測**）。
- 外鄉人 M1.4 靜態分析：`/home/node/.orca/bots/bot-2/M14-VAE-DECODE-NOTES.md`（item 230；其 staged patches 在 `/home/node/.orca/bots/bot-2/m14_patch/`，未 apply）。
