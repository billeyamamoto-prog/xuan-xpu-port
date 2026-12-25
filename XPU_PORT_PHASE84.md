# XPU 第八十四階段：Roadmap M1.4 — p11_run / vendored ComfyUI VAE 內部 Profiling（拆解 55.5 s decode、10.5 s gap、audio/mux）（item 340）

日期：2026-12-26（CST 02:40–02:58；UTC 18:40–18:58）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p84`（由 `/tmp/xuan-xpu-p83` `cp -a` 派生；**保留**）；`/tmp/xuan-xpu-p83`、`p82`、`p81`、`p75`… 保留未改 · bot-2 / NIMNIM 原檔唯讀 · 未改 owner venv／`~/h3-intel`（vendor 唯讀；profiling 用 tree 內 `vendor_snapshot` 唯讀 copy）／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit · **冇傳私密資料**。
環境：B70 Arc Pro B70（256 CU）、oneAPI DPC++ 2026.2.1、oneDNN 2026.1.1、owner venv torch 2.15.0+xpu、xpu-smi 2.2.0、uptime 13:58→14:01（連續、冇 reboot）。**pre-run baseline（02:52 CST／18:52Z）resets=0 / Oops=0 / OOM=0 / zombies=0 / healthy=3 / GPU idle 228 MiB / temp 41 °C / host avail 29,064 MiB / xpu-smi ps nodata=1 / leftover p11_run=0。**

> **本階段一句話**：在 p84 tree 的 `p11_run.py`（**copy**，唔動 validated path 原檔）＋ tree 內 byte-identical 的 vendor ComfyUI snapshot 加上 **env-gated（預設關閉，`P84_VAE_PROFILE=1`）** 的 O(1) 計時 wrapper（13 個 p11_run span ＋ 18 個 vendor/ decoder sub-span；冇改 math/tensor/輸出）；**一次 gated GPU run**（`p84_vae_profile_default_124f`，同 p82 default latents a211c114…、124f/1344×768、vendor ComfyUI VAE）：rc=0、**GATE PASS**、wall **68.860 s**（p83 70.968，−2.11 s 噪音）、video load 0.116 / **decode 55.417 s** / audio load 0.078 / audio decode 1.816 / mux 1.701 / total 67.579；**timings-internal gap 8.452 s**（p83 10.518）。**新 profiling 把 gap 拆實**：comfy import **1.830 s**、`np.save(frames_uint8.npy)` 384 MB **4.761 s（80.7 MB/s，最大單項）**、5 張 preview PNG **1.089 s**、frames→uint8→CPU **0.377 s**、殘餘 0.395 s（audio detach／json／prints）；**decode 55.417 s 之中只有 4.146 s（7.5 %）係 CPU-side enqueue（tile loop/Python），其餘 ~50.9 s（92.5 %）係 device-async 時間（torch-xpu op 執行）** → **decode 係 GPU-bound，唔係 Python/copy overhead**；VRAM peak 6,296 MiB、host avail min 25,769 MiB、power 252 W、core 56 °C／mem 66 °C、resets 0→0、Oops/OOM/zombies 0→0、healthy 3→3、0 事故、0 retry、**輸出 mp4/wav/frames/previews 全部同 p83 byte-identical（sha256 3a4c13da… / d5bb3569… / 75ce3e6a…）** → profiling 唔影響輸出。**外鄉人 M1.4 patch 係針對 HIP-vocab C++ stack（`vae_perf_opt`/`video_vae_gpu.cpp`），唔係 Phase-52 vendor path → 未 apply、唔適用**；Phase 85 的排序建議見 §7（最安全、回報最高：先做 `np.save`＋previews＋frames→uint8＋audio overlap 的 **host-side 6.4 s**，再考慮 vendor tile/format 或 C++ VAE 路徑）。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 340，Roadmap M1.4）** | (1) p84 tree＋ env-gated（預設關閉）p11_run/vendor VAE 內部 profiling patch（non-invasive、不改輸出/parity、不加 kernel/memory）；(2) 一次 gated baseline profiling run（安全；timeout 900 s INT＋45 s grace；單 process/queue/handle；VRAM<28GiB；host RAM headroom；監控 xpu-smi/dmesg/zombie/owner）；(3) 文件/交接（`XPU_PORT_PHASE84.md`、`xpu/phase84/patches/`、`samples/p84_vae_inner/`）；不 commit、不 retry、唔跑第二 shape/run。 |
| **tree（B70 `/tmp/xuan-xpu-p84`，保留）** | `cp -a /tmp/xuan-xpu-p83`（含 `p83_run_vae.sh` 等；已移除 p83 自己的 `runs/p83_vae_default_124f` 避免覆寫）＋新增：`work/xpu/phase11/p84_prof.py`（md5 **e3dddddd…**，no-op；預設 `enabled()==False`）、`work/xpu/phase11/p84_prof_impl.py`（md5 **dbd428e9…**，active profiler + vendor hooks）、`work/xpu/phase11/p11_run.py`（md5 **4954a0ad…**，instrumented copy；原檔 `p11_run.py.p84.orig` md5 **5e63083b…** 保留）、`p84_patch_p11.py`（md5 **56fe7db2…**，literal-replacement patcher；2 global＋13 run_vae_stage edits）、`p84_p11_run_py.diff`（md5 **49cc6c21…**，212 lines）、`p84_run_vae.sh`（md5 **247e6f80…**）、`p84_health_{baseline,final}.out`、`vendor_snapshot/ComfyUI/`（唯讀 `tar` copy，excl `__pycache__`；`comfy/ldm/minimax/vae.py` md5 **46834758…**、`comfy/sd.py` md5 **fb5879f9…** = owner tree 原值）。**冇 build**（純 Python runner 改動；`build/libp10dit.so` md5 7451dda5… 唔變、`--stage vae` 唔 load 佢）；**冇 ASan**（冇新 C++ 碼）。 |
| **profiling 方法（env-gated；預設 OFF）** | `P84_VAE_PROFILE=1`（default unset → `p84_prof.enabled()==False`，只 import 一個無副作用的 no-op module；validated path 行為不變，已用 owner venv 驗 default import `PROF.enabled()==False`、`VENDOR`=owner path、impl 唔 import）。開啟時：`p84_prof_impl.Prof`（per-span `perf_counter_ns` accumulator＋event log，O(1)/跨 span、鎖保護）在 `run_vae_stage()` 13 個 span ＋ `install_vendor_hooks()` monkey-patch vendor（`comfy.ldm.minimax.vae.MiniMaxH3VideoVAE.decode/decode_temporal/tiled_decode/_adaptive_decode/_decode_pixels/_decode_tile_row/_finalize_pixels/post_quant_conv`、`comfy.sd.VAE.decode`、module 函式 `unpatchify/create_token_ids`、`ViT3DDecoder.forward`、`TransformerBlock.forward/post_attention`、`Attention.attend/attention/rms_rope`、`FeedForward.forward`）→ 行為同原函式一模一樣（只加計時）；`P84_PROF_SYNC=1`（可選 stream sync，本次 **unset**）、`P84_PROF_TORCH=1`（可選 CPU-side torch.profiler，本次 **unset**）、`P84_VENDOR`（本次 = tree 內 vendor_snapshot/ComfyUI，**byte-identical** 於 owner tree）。**`R9700_VAE_PROFILE` 仍然不在這條 path（同 Phase 83；只存在 worktree HIP-vocab `video_vae_gpu.cpp`）。** |
| **Run 1（唯一 gated GPU run）`p84_vae_profile_default_124f`** | `env P84_VAE_PROFILE=1 P84_VENDOR=$R/vendor_snapshot/ComfyUI P84_PROF_SYNC unset P84_PROF_TORCH unset P84_OPT unset`；`p11_run.py --stage vae --te-dir $R/te_124f --out-dir $RUN/out --latents-pt $R/runs/p82_default_res8/out/final_latents.pt --frames 124 --width 1344 --height 768 --seed 4242 --name xuan_p84_$TAG`；**rc=0、GATE PASS**（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3）、wall **68.860 s**；timings_vae **video load 0.116 / video decode 55.417 / audio load 0.078 / audio decode 1.816 / mux 1.701 / total 67.579**（p83: 0.175/55.526/0.351/1.833/1.747/69.624）；**timings-internal gap 8.452 s**（`total − (decode+audio+mux+loads)`）；**wall−total 1.281 s**（process 起動/結尾）；VRAM peak **6,296 MiB**（avg 5,763）、host avail min 25,769（max 29,072）、power peak 252 W（avg 206.8）、core 56 °C／mem 66 °C、util 100 %（avg 79.4 %）、mon×31 / host×36 samples；輸出 mp4 5,429,415 B sha **3a4c13da…**、wav 662,444 B sha **d5bb3569…**、frames_uint8.npy 383,975,552 B sha **75ce3e6a…**、previews×5 sha **同 p83**；**0 事故、0 retry、1 個 gated run total**。 |
| **與 Phase 83 比較** | wall 70.968→**68.860**（−2.11 s）；decode 55.526→**55.417**（−0.109）；audio 1.833→1.816；mux 1.747→1.701；loads 0.526→0.194；**gap 10.518→8.452（−2.07 s）**；timings total 69.624→67.579；**所有輸出 byte-identical**（frames/mp4/wav/previews 的 sha256 全部相同，見 §3.3）→ 差異純屬 run-to-run 噪音（Phase-52/83 亦有 ±1–2 s variance），profiling overhead 可視為 ~0（~50 個 span × 幾千次調用 = ms 級，且 wall 反而更低）。 |
| **gap 分解（本階段新量到，8.452 s）** | comfy import **1.830 s**、`np.save(384 MB)` **4.761 s（最大單項；80.7 MB/s）**、previews 5 PNG **1.089 s（≈218 ms/張）**、frames→uint8→CPU **0.377 s**、residual **0.395 s**（audio_out.detach().cpu / json / prints）→ **sum 8.452 s**。（另 `wall−total 1.281 s` = process start＋torch import）。**之前 Phase 83 只能講「10.5 s 未具名」；本階段實證：decode 外的工作是主因（8.06/8.45 s 已具名），decode 內係 GPU-bound。** |
| **decode 55.417 s 的內部** | `t3.video_vae_decode_full` 55.413 = `v.decode` 55.077 = `v.decode_temporal` 55.027；其中 `_adaptive_decode`/`tiled_decode` **4.146 s（7 chunks；CPU-side enqueue wall，包 `_decode_pixels` 4.081、`vu.forward` 4.063、`vu.block_forward` 3.839（2016 calls = 36 blocks × 56）、`vu.post_attention` 2.177、`vu.attend` 1.654、`vu.ff_forward` 1.495、`vu.rms_rope` 0.529、`vu.attention` 0.147）**；**decode − tiled_decode(CPU span) = 50.88 s（92.5 %）係 device-async 時間**（torch-xpu queued kernels；caller 每個 op 是 async，per-span wall 只有 CPU enqueue/同步點）。**結論：decode 係 GPU/device-bound（~27.3 ms per block wall vs 2.0 ms CPU enqueue per block），唔係 Python overhead；想省 decode 時間要減 device 工作（更少 tile／更少 overlap 重算／更大 tile／更好 conv format），唔係改 Python loop。** |
| **10.5 s gap 的解釋（對 Phase 83 假說）** | Phase 83 報告列「frames→uint8＋np.save 384 MB＋previews 係最大候選（~10.5 s 暫大部分）」。**本階段確認：其中 6.22 s（np.save 4.761＋previews 1.089＋frames→uint8 0.377）＋ comfy import 1.830 s = 8.06 s（95 % 的 gap，8.452 s）全部係 decode 之外、timings 之外嘅 host-side 工作**；residual 0.395 s。**decode 內唔存在「未具名」開銷**（tiled_decode 只佔 4.15 s，已在 profiler 內被 block/attention/ff 拆解）。**外鄉人 M1.4 的「weight load 2–4 s」被否定（load file 10 ms + construct 105 ms）；「per-tile H2D/D2H/launch 1–3 s」及「DiT→VAE transition」在 vendor 路徑上唔存在**（vendor 直接 GPU tensor，冇 per-tile H2D；tile loop CPU 只 4.15 s，其中已含 launch）。 |
| **gates / health** | gate.log before（18:52:47Z: resets 0/oops 0/oom 0/zombies 0/healthy 3/avail 29,089 MiB/GPU util 0/58 W/41 °C/228 MiB/ps nodata=1/leftover 0）→ after（18:53:58Z: 同上，avail 28,732、GPU util 0、62 W、47/54 °C、228 MiB、leftover 0）→ `RESET 0→0 OOPS 0→0 OOM 0→0 ZOMBIES 0→0`；收尾（18:55:12Z：resets 0 / oops 0 / oom 0 / zombies 0 / healthy 3 / util 0 / 59 W / 43/44 °C / GPU mem 228 MiB idle / avail 29,079 MiB / leftover 0 / ps nodata=1）。**0 事故**。 |
| **結論 / 下一步（Phase 85+）** | **M1.4 現況：VAE stage 69.6→67.6 s；decode 55.417 s 係 device-bound（92.5 %），唔可以 Python 慳；host-side gap 8.452 s 係可以即省嘅免費空間（最安全）——`np.save` 4.761＋previews 1.089＋frames→uint8 0.377＋comfy import 1.830＋residual 0.395 = 8.45 s，其中可 overlap/簡化：np.save（thread／`np.memmap`／先寫 raw bytes 唔經 numpy 逐段）＋previews（defer 到最後／thread）＋frames→uint8（chunked，減少 peak＋可同 next step overlap）＋audio load/decode（thread 同 mux overlap）；**最保守可即省 ~3.5–4.5 s**（np.save thread 4.76 + previews thread 1.09 + audio overlap 1.8 ≈ 7.6 s，但受 GIL/磁碟及順序限制，實測要 Phase 85 一次過量）；加上 **decode 的 vendor tile/format 優化（needs vendor-compatible hook: `preferred_decode_tile`/`tile_size` 512→105 tiles, 768→42 tiles；但要先量 device time/VRAM/parity）** 或 **改用 C++ VAE 路徑**（另一條 stack，要另立 milestone；Phase 29 standalone 274.85 s vs Phase 52 vendor 55.37 s）。** |

---

## 1. 背景 / 本階段目標（item 340）

- Roadmap M1.4（`ROADMAP.md` §M1.4）：Video VAE Decode（55.37 s）無損快贏 — 先補齊 VAE 細部 Profiling（查明 10.09 s 未明開銷；拆解 3D Conv/GroupNorm+SiLU/Reorder 佔比），之後 oneDNN ndhwc/blocked、動態大 tile（512/768）、Audio/Mux overlap、weight-resident；目標 VAE stage ≤48–54 s，gold parity video relL2 0.0387／cos 0.9994。
- Phase 83（`XPU_PORT_PHASE83.md`，item 320）完成：確認 Phase-52 VAE stage 的真實路徑係 **vendored ComfyUI Python**（`comfy.sd.VAE.decode` → `comfy.ldm.minimax.vae.MiniMaxH3VideoVAE.decode/decode_temporal/tiled_decode/_decode_tile_row`）；`R9700_VAE_PROFILE` 只存在 worktree `src/codecs/video_vae`（HIP-vocab，唔在 p83 tree）；1 個 gated baseline：wall 70.968 s、video decode 55.526、audio 1.833、mux 1.747、total 69.624、**gap 10.518 s 未具名**、VRAM peak 6,296 MiB、0 事故。
- 外鄉人 M1.4（`/home/node/.orca/bots/bot-2/M14-VAE-*.md`、`m14_patch/`）：靜態分析＋staged patches（`P10_VAE_CONV3D_ANY`/`P10_VAE_TILE_SIZE`/`P10_VAE_WEIGHT_RESIDENT`/`P10_VAE_OVERLAP_AUDIO_MUX`）全部針對 **HIP-vocab C++ stack**（`vae_perf_opt.{cpp,hpp}`、`video_vae_gpu.cpp`）＋ `p11_run.py` setdefault。**未 apply（read-only，唔喺 worktree，未 compile 未 run）**，且與 Phase-52 vendor path 唔同 → Phase 83 已記 blocker。
- 本階段目標：(1) 從 p83 copy 得 p84 tree（唔改 p83/validated tree/worktree/bot-2/NIMNIM、不 commit）；(2) 在 p84 tree 的 p11_run.py/相關 runner 加 env-gated（預設關閉）最小計時/profiling，量度 decode 內部與 postprocess/audio/mux/sync/I/O；(3) **一次** gated baseline profiling run（安全；timeout 900 s INT＋45 s grace；單 process/queue/handle；VRAM<28 GiB；host RAM headroom；監控；無 retry、唔跑第二 shape/run）；(4) `XPU_PORT_PHASE84.md` 更新、`xpu/phase84/patches/`、`samples/p84_vae_inner/`；不 commit；唔傳私密資料。

---

## 2. 設定

### 2.1 本階段實際路徑（同 Phase 52/83）

- `xpu/phase11/p11_run.py --stage vae` → `run_vae_stage(args, t_total0)`：`torch.load(final_latents.pt)` → `sys.path.insert(0, VENDOR)` → `import comfy.sd, comfy.utils, comfy.model_management as mm` → `comfy.utils.load_torch_file(VIDEO_VAE, safe_load=True, return_metadata=True)` → `comfy.sd.VAE(sd=vsd, metadata=vmd, device=mm.vae_device(), dtype=torch.bfloat16)` → `vvae.decode(x_v.to(device=..., dtype=torch.float32))`（`torch.no_grad()`）→ `frames` → `(frames.clamp(0,1)*255).round().to(torch.uint8).cpu()` → `np.save(frames_uint8.npy)` → PIL previews ×5 → audio VAE（fp32）→ PyAV h264 crf20/preset fast + AAC 32 kHz mux → wav（wave）→ `timings_vae.json`。
- `comfy.sd.VAE.decode`（vendor `sd.py`）→ `memory_used_decode` → `load_models_gpu([patcher], memory_required=…, force_full_load=…)` → preallocate `torch.empty(decode_output_shape(...))`（`comfy_has_chunked_io=True`）→ `self.first_stage_model.decode(samples, output_buffer=…)` → `MiniMaxH3VideoVAE.decode`（`z*std+mean` → `decode_temporal` → `_adaptive_decode` → `tiled_decode`（`split_tiles`→`_decode_tile_row`→`_decode_pixels`→`ViT3DDecoder.forward`）→ blend/copy（`canvas`）→ `_finalize_pixels` → `write_part`）。
- 124f／1344×768（latent 37×48×84）：temporal chunks **7**（tokens_chunk_size 5、token_drop 3、token_overlap 2）；spatial tiles/chunk **28**（768: 4 rows×starts [0,160,336,512] overlaps [96,80,80]；1344: 7 cols×starts [0,176,352,528,704,896,1088] overlaps [80,80,80,80,64,64]）；**196 tiles total**（同 Phase 29/83）。
- 輸出：`frames_uint8.npy` (124, 768, 1344, 3) uint8 383,975,552 B；mp4 5,429,415 B；wav 662,444 B；preview_{000,031,062,093,123}.png。

### 2.2 Phase 83 的 reference 數字（唯讀 sample，未重跑）

- `samples/p83_vae_profile/runs/p83_vae_default_124f/out/timings_vae.json`：video load 0.175202、video decode 55.526024、audio load 0.351117、audio decode 1.833255、mux 1.747338、total 69.624490（run json wall 70.96798）。
- 同 anchor：`samples/p52_omni_bench/.../port_warm01/timings_vae.json`：0.106/55.537/0.069/1.793/1.936/67.736（wall 69.047；timings-internal gap 8.470；wall-level gap 9.781）。`samples/p11_1344x768_124f/res8/timings_vae.json`（不同 anchor）：0.101/55.372/0.068/1.784/1.812/67.960。
- Phase 83 的 gap 定義：`timings total − (decode+audio+mux+loads)` = 10.518 s；「stage wall − timings total」= 1.343 s。Phase 52 warm01 對應 8.470／1.311。
- Phase 83 報告列出的「最大 gap 候選」：frames→uint8→CPU、np.save 384 MB、previews — **本階段證實其為真（見 §3.2）**。

### 2.3 `/tmp/xuan-xpu-p84` 內容（B70）

- `cp -a /tmp/xuan-xpu-p83 /tmp/xuan-xpu-p84`（164 MB；p83 未改，md5 不變）；再 `rm -rf /tmp/xuan-xpu-p84/runs/p83_vae_default_124f`（避免覆寫 p83 單次 run 的輸出，因為 tag/name 會同名；`p83_run_vae.sh` 仍留在 tree，未用）。
- 新增／覆寫：
  - `work/xpu/phase11/p84_prof.py`（md5 **e3dddddd5ba04fe6bb4882473f67aef6**，no-op profiler + `run_section`；預設 `enabled()` False）；
  - `work/xpu/phase11/p84_prof_impl.py`（md5 **dbd428e9e031c12a8f7af51701448ad3**，active profiler：`Prof`/`install_vendor_hooks`/`install_module_hooks`/`torch_prof_cm`/`prof_env`）；
  - `work/xpu/phase11/p11_run.py`（md5 **4954a0ad9502d311f5123e7a66113d37**，instrumented copy；原檔 `p11_run.py.p84.orig` md5 **5e63083b56c395d4cbbd0c160a875b31** 保留）；
  - `p84_patch_p11.py`（md5 **56fe7db2f51aaba1143940b7fe8125a7**；literal-replacement patcher：2 global edits + 13 `run_vae_stage` edits；`--check` 可在未套用時驗）；
  - `p84_p11_run_py.diff`（md5 **49cc6c21644cf3429a500e8ad0ad2299**，212 lines）；
  - `p84_run_vae.sh`（md5 **247e6f80dbfab72584e4d8ab5900514a**）;
  - `p84_health_baseline.out`、`p84_health_final.out`；
  - `vendor_snapshot/ComfyUI/`（唯讀 copy；808 MB；`tar --exclude=__pycache__`；`comfy/ldm/minimax/vae.py` md5 46834758…、`comfy/sd.py` md5 fb5879f9… = owner tree；owner 原檔冇改）；
  - `runs/p84_vae_profile_default_124f/`（唯一新 run）：`out/`（frames_uint8.npy、preview_{000,031,062,093,123}.png、timings_vae.json、xuan_p84_p84_vae_profile_default_124f.mp4/.wav、sha256sums.txt）、`run.log`、`gate.log`、`env_snapshot.txt`、`mon.log`、`host_mem.log`、`mon_summary.json`、`rc.txt`、`wall.txt`。
- **冇改** worktree validated tree（`xpu/phase11/p11_run.py` 原檔唔郁）、owner vendor、bot-2/NIMNIM 原檔；**冇 build**；**冇 commit**；p83/p82/p81/p75… 保留未改。

### 2.4 source diff（`xpu/phase84/patches/p84_p11_run_py.diff`）

- 2 個 global edits（在 `run_vae_stage` 以外，但只在 tree 的 copy）：
  1. import 區塊：`import p84_prof as PROF`；若 `PROF.enabled()` 則載入 `p84_prof_impl`（`P84_PROF_IMPL` 可覆寫）並建 `Prof()`。`HERE` 先用 `__file__` 計 `_p84_dir`（避免 HERE 尚未定義）。
  2. `VENDOR = os.environ.get("P84_VENDOR") or "<owner path>"`（預設＝owner path，行為不變）。
- 13 個 `run_vae_stage()` 內 edits：每個都係「`_t = _pc() if _prof_on else None` … `if _prof_on: _pp.add(name, _t, _pc())`」的 pair，包住：latents load、comfy import、video load_file、video construct、video latent→device、video decode、frames→uint8、np.save、previews、audio load_file、audio construct、audio latent→device、audio decode、mux（video loop / audio encode / close / 整體）、wav pcm convert、wav write；最後 `PROF.run_section(...)` 一行 print（`[p84-prof]` + `P84_PROF {json}`）。
- 所有 edit 都係 `if _prof_on` guard；`_prof_on = PROF.enabled()` 預設 False；env unset 時只係一堆 `_t = None`、`if False` 分支 → **validated path 不變（行為相同、無新 math、無輸出改動）**。
- `p84_prof_impl.install_vendor_hooks()`（只在 `_prof_on` 時呼叫）：對 `comfy.ldm.minimax.vae` 模組的 class/module-level 函式做 in-place `setattr` wrapper（每個 wrapper 只係 `t=_pc(); try: return orig(*a,**k) finally: _G.add(label,t,_pc())`）；唔改原函式 body、唔改 tensor/math；包 `comfy.sd.VAE.decode`（n=2：video + audio）以及 `MiniMaxH3VideoVAE` 的 decode/decode_temporal/tiled_decode/_adaptive_decode/_decode_pixels/_decode_tile_row/_finalize_pixels/post_quant_conv、`unpatchify`、`create_token_ids`、`ViT3DDecoder.forward`、`TransformerBlock.forward/post_attention`、`Attention.attend/attention/rms_rope`、`FeedForward.forward`。
- `P84_PROF_SYNC=1`（可選）會在每個 wrapper 之後 `torch.xpu.synchronize(dev)` → 會令跨 span 變成「同步 wall」（量 device 時間用），但會改變 async pipeline 的行為／時間 → **本 run 未開（unset）**，所以上面所有 span 都係「CPU-side enqueue wall」（除 decode 整體係 wall 包含 async wait）。`P84_PROF_TORCH=1`（可選）會在 `vvae.decode` 外圍開 CPU-side `torch.profiler.profile`（`likes self_cpu_time_total/self_xpu_time_total`），本 run **unset**。

### 2.5 pre-run 檢查（CPU／preflight，冇 GPU 動作）

- `python -m py_compile` OK：`p11_run.py`（instrumented）、`p84_prof.py`、`p84_prof_impl.py`。
- `p84_patch_p11.py --check`（DRY_RUN）→ 「OK: 15 edits apply cleanly (2 global + 13 run_vae_stage)」；未套用時可驗。
- 預設路徑 import（owner venv、未設 `P84_VAE_PROFILE`）→ `PROF.enabled()==False`、`VENDOR` = owner path、`PROF.implementation is None`；`import p84_prof` 唔讀 env、唔做時間。
- 開啟路徑（`P84_VAE_PROFILE=1 P84_VENDOR=…/vendor_snapshot/ComfyUI`）→ impl 載入、`Prof()` 存在、`install_vendor_hooks()` 包到 `MiniMaxH3VideoVAE.decode`（真 comfy import ~2.0 s，CPU；冇 GPU 動作）；`torch_prof_cm()` 在 `P84_PROF_TORCH` unset 時回 None。
- vendor snapshot md5 == owner source md5（`vae.py` 46834758…、`sd.py` fb5879f9…）→ import path 指向 snapshot 係 byte-identical module。
- **冇 GPU 動作 preflight**（無 dry-run/smoke GPU run：只一次 gated run 的原則）。

### 2.6 runner（`p84_run_vae.sh`；同 p83 安全包絡）

- cwd `/tmp/xuan-xpu-p84`；`bash ./p84_run_vae.sh <tag> <timeout_s>`：baseline snap（resets/oops/oom/zombies 必須 0，否則 exit 4 唔跑）→ 2 s xpu-smi sampler ＋ 2 s host MemAvailable sampler → env_snapshot（tag/timeout；`P84_VAE_PROFILE/P84_PROF_SYNC/P84_PROF_TORCH/P84_OPT/P84_VENDOR`、`P11_ATTN_MICRO*`、`P10_VSCALE`、`P10_VAE_*`、`R9700_VAE_PROFILE`、lib md5、src md5×5、vendor snapshot vs owner md5、latents sha256、torch、icpx）→ `cd $R/work; export PYTHONUNBUFFERED=1; export P84_VAE_PROFILE="${P84_VAE_PROFILE:-1}"; export P84_VENDOR="${P84_VENDOR:-$R/vendor_snapshot/ComfyUI}"` → `timeout -k 45 --signal=INT 900 python xpu/phase11/p11_run.py --stage vae --te-dir $R/te_124f --out-dir $RUN/out --latents-pt $R/runs/p82_default_res8/out/final_latents.pt --frames 124 --width 1344 --height 768 --seed 4242 --name "xuan_p84_$TAG"` → after snap → gate（RESET/OOPS/OOM/ZOMBIES 不變、rc=0、run.log 有 vae timings 行＋`P84_PROF ` 行、out 有 .mp4）→ PASS/FAIL（FAIL 唔 retry）。
- 實際指令：`cd /tmp/xuan-xpu-p84 && bash ./p84_run_vae.sh p84_vae_profile_default_124f 900`。
- env_snapshot 記錄（實際）：`P84_VAE_PROFILE=<unset> P84_PROF_SYNC=<unset> P84_PROF_TORCH=<unset> P84_OPT=<unset> P84_VENDOR=<unset>`（即 shell 環境係 unset；runner 內部 export default `P84_VAE_PROFILE=1 P84_VENDOR=$R/vendor_snapshot/ComfyUI`），`P10_VAE_*` 全部 `<unset>`、`R9700_VAE_PROFILE=<unset>`、lib md5 7451dda5…、p11_run 4954a0ad…、p84_prof e3dddddd…、p84_prof_impl dbd428e9…、p8 524e57e2…、p6 b1218f16…、vendor snapshot md5 == owner md5、latents sha256 a211c114…、torch 2.15.0+xpu。

---

## 3. 結果

### 3.1 全部 GPU runs（本階段 1 個 gated run）

| # | tag | env | rc | wall | video load / decode | audio load / decode | mux | timings total | timings-internal gap | VRAM peak | host avail min | power peak | temp core/mem | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Run 1** | `p84_vae_profile_default_124f` | `P84_VAE_PROFILE=1`、`P84_VENDOR=vendor_snapshot`；`P84_PROF_SYNC`/`TORCH`/`OPT` unset；`P10_VAE_*`/`R9700_VAE_PROFILE` unset | **0** | **68.860 s** | 0.116 / **55.417 s** | 0.078 / 1.816 s | 1.701 s | **67.579 s** | **8.452 s** | **6,296 MiB** | 25,769 MiB | 252 W | 56 / 66 °C | **PASS**（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3） |

- 冇其他 GPU run（冇 smoke、冇 second shape、冇 retry）。monitor：xpu-smi ×31 samples（util peak 100 %、avg 79.4 %、power peak 252 W、avg 206.8、VRAM peak 6,296 MiB top3 [6295,6296,6296]、avg 5,763; temp core peak 56、mem 66）；host ×36 samples（avail min 25,769 / max 29,072 MiB）。
- 輸出（B70 `/tmp/xuan-xpu-p84/runs/p84_vae_profile_default_124f/out/`）：mp4 5,429,415 B sha256 **3a4c13da…**；wav 662,444 B sha256 **d5bb3569…**；frames_uint8.npy 383,975,552 B sha256 **75ce3e6a…**；preview_000/031/062/093/123.png sha256 = 2e372494… / e6eed331… / ec59a466… / 5284dc11… / a0b78a1d…（**全部同 p83**）。
- run.log 有 `[orch]` 行 + `[p84-prof]` marked lines + 一行 `P84_PROF {json}`；**2 個已知 bug**（profiling helper 的 `total_s` 用錯時鐘 → 見 §4.1；不影響各 span 的 `total_ms`、`n` 及 timings_vae.json）。

### 3.2 新 profiling breakdown（`P84_VAE_PROFILE=1`；係 run.log 的 `[p84-prof]` 行）

**A) decode 之外（timings 劃入 gap 的部分）**

| span | n | total_ms | 說明 |
|---|---:|---:|---|
| `t3.latents_torch_load` | 1 | 8.99 | torch.load(final_latents.pt) |
| `t3.sys_path_comfy_import` | 1 | **1,829.91** | `sys.path.insert` + `import comfy.sd/utils/model_management`（CPU） |
| `t3.video_vae_load_file` | 1 | 10.43 | safetensors load（CPU） |
| `t3.video_vae_construct` | 1 | 105.18 | `comfy.sd.VAE(...)` construct |
| `t3.video_latent_to_device` | 1 | 3.98 | `.to(xpu, f32)` |
| `t3.frames_to_uint8_cpu` | 1 | **377.38** | `(frames.clamp(0,1)*255).round().to(uint8).cpu()` |
| `t3.np_save_frames_uint8_npy` | 1 | **4,761.07** | **384 MB 寫檔 = 80.7 MB/s；最大單項** |
| `t3.previews_pil_png` | 1 | **1,089.17** | 5 PNG（≈218 ms/張） |
| `t3.audio_vae_load_file` | 1 | 6.11 | |
| `t3.audio_vae_construct` | 1 | 71.82 | |
| `t3.audio_latent_to_device` | 1 | 0.31 | |
| `t3.wav_pcm_convert` | 1 | 0.34 | |
| `t3.wav_write` | 1 | 0.54 | |
| `t3.mux_audio_encode` | 1 | 43.91 | （包含在 mux_pyav 內） |
| `t3.mux_close` | 1 | 0.07 | （包含在 mux_pyav 內） |

**B) decode（`t3.video_vae_decode_full` 55,412.8 ms；`sd.decode` n=2: video 55,412.8 + audio 1,815.9 = 57,228.7 吻合）**

| span | n | total_ms | 說明 |
|---|---:|---:|---|
| `v.decode` | 1 | 55,077.5 | 與 `t3.video_vae_decode_full` 差 335 ms（wrapper/vvae.decode 介面 overhead；無 sync） |
| `v.decode_temporal` | 1 | 55,027.3 | |
| `v._adaptive_decode` / `v.tiled_decode` | 7 | 4,146.3 | **CPU-side enqueue wall（7 chunks）** |
| `v._decode_pixels` | 56 | 4,080.95 | 56 = 7 chunks × 8 個 batch group（每 group ≈ 3.5 tiles） |
| `vu.forward` | 56 | 4,062.90 | `ViT3DDecoder.forward` 每次 batched call |
| `vu.block_forward` | 2016 | 3,838.63 | 36 blocks × 56 calls |
| `vu.post_attention` | 2016 | 2,177.03 | to_out + FF（nested） |
| `vu.attend` | 2016 | 1,653.73 | |
| `vu.ff_forward` | 2016 | 1,495.08 | |
| `vu.rms_rope` | 2016 | 529.14 | |
| `vu.attention` | 2016 | 147.30 | |
| `vu.unpatchify` | 56 | 1.01 | |
| `vu.create_token_ids` | 56 | 24.19 | |
| `v._finalize_pixels` | 8 | 0.36 | |
| `v._decode_tile_row` | 28 | 0.02 | generator（時間很小；因 batching 在 `next(tiles)` 中） |
| `v._decode_pixels` − `vu.forward` | — | 18.05 | forward 以外的 token/embedding 小操作 |
| `t3.audio_vae_decode_full` | 1 | 1,815.85 | |
| `t3.mux_pyav` | 1 | 1,701.04 | video encode loop 1,656.28 / audio encode 43.91 / close 0.07 |
| `t3.mux_video_encode_loop` | 1 | 1,656.28 | PyAV `VideoFrame.from_ndarray` + `vstream.encode` + mux（124 frames） |
| `t3.audio_vae_construct` | 1 | 71.82 | |

**C) 解讀（最關鍵）**

- **decode 55.417 s 係 device-bound**：tiled_decode（包括 `_decode_pixels`→`vu.forward`→`block_forward` 的 Python enqueue）只佔 **4.146 s（7.5 %）**；其餘 **50.9 s（92.5 %）係 torch-xpu 的 asynchronous device 執行時間**（caller 每個 op 只係 async launch，wall 時間係落到 device 的實際時間/stream back-pressure）。per-block：wall 27.3 ms vs CPU enqueue 2.0 ms（~13×）。**所以唔可以靠改 Python loop 省 decode；要靠減少 device 工作（更少 tiles、更少 overlap 重算、更大 tile、更好的 conv format、或改 C++/oneDNN path）**。
- **唔存在「weight load 2–4 s」**：load_file 10.4 ms + construct 105.2 ms；亦唔存在 vendor path 的 per-tile H2D/D2H（vendor 一直係 GPU tensor，冇 per-tile copy）。
- **tiled_decode 內冇一項「未具名」**：4.146 s = `_decode_pixels` 4.081（其中 vu.forward 4.063，block_forward 3.839）＋ 其餘 0.065（blend/canvas copy、split_tiles、_finalize_pixels 等）；都係 nested spans，重疊覆蓋。
- **audio decode 1.816 s**：已包在 `t3.audio_vae_decode_full`；其中 CPU enqueue vs device 未拆（audio VAE 係 `MiniMaxH3AudioVAE`，不在 MiniMaxH3VideoVAE wrapper 範圍；只量到整體 wall）。mux 1.701 s 係 video encode loop 1.656 + audio encode 0.044 + close 0.0001。

### 3.3 gap 分解（timings-internal 8.452 s 的歸屬）

| 項目 | s | 佔 gap |
|---|---:|---:|
| comfy import（`sys_path_comfy_import`） | 1.830 | 21.7 % |
| frames→uint8→CPU | 0.377 | 4.5 % |
| **np.save 384 MB** | **4.761** | **56.3 %** |
| previews（5 PNG） | 1.089 | 12.9 % |
| residual（audio_out.detach().cpu／json／prints／timer overhead） | 0.395 | 4.7 % |
| **sum** | **8.452** | 100 % |

- `wall − timings total = 1.281 s` ＝ process start（python + torch import ≈1.3 s，與 p83 的 1.343 一致）＋ log 行。
- 驗算：8.057（1.830+0.377+4.761+1.089）+ 0.395 = 8.452；8.452 + loads 0.194 + decode 55.417 + audio 1.816 + mux 1.701 + wall−total 1.281 = 68.860 ✓（wall）。
- **與 Phase 83 對比**：Phase 83 報「10.518 s 未具名」；本階段證明其中 **~8.45 s 係 decode 外、timings 外的 host 工作（np.save 4.76、import 1.83、previews 1.09、frames→uint8 0.38、residual 0.40）**，而且 **decode 內無「未具名」大項**；Phase 83 的「最可能候選（frames→uint8＋np.save 384 MB＋previews）係 10.5 s 暫大部分」**成立**（實測 6.22 s＝73 % of 8.45），外加 comfy import 1.83 s 係新發現。
- Phase 52 warm01 的 timings-internal gap 8.470 vs 本 run 8.452 → **gap 本身其實係穩定在 8.45–8.47 s 級（Phase 83 的 10.518 是高 variant）**；本 run 的 8.452 與 Phase 52 warm01 的 8.470 幾乎一樣 → 兩次一致。

### 3.4 與 Phase 83 對照

| 項目 | p83 Run 1 | p84 Run 1 | 差 |
|---|---:|---:|---:|
| video VAE load | 0.175 | 0.116 | −0.060 |
| video decode | 55.526 | 55.417 | −0.109 |
| audio VAE load | 0.351 | 0.078 | −0.273 |
| audio decode | 1.833 | 1.816 | −0.017 |
| mux | 1.747 | 1.701 | −0.046 |
| timings total | 69.624 | 67.579 | −2.045 |
| timings-internal gap | 10.518 | 8.452 | −2.066 |
| wall | 70.968 | 68.860 | −2.108 |
| wall − total | 1.343 | 1.281 | −0.062 |
| VRAM peak | 6,296 | 6,296 | 0 |
| host avail min | 24,796 | 25,769 | +973 |
| power peak | 253 | 252 | −1 |
| temp core/mem | 57/66 | 56/66 | — |
| outputs | sha 3a4c13da…/d5bb3569…/75ce3e6a… | **一樣** | byte-identical |

- profiling overhead：每個 span 一次 `perf_counter_ns` + dict add，總數約 13 te + 2016×5+56×4 ≈ 10k 次 → < 5 ms 級；本 run wall 反而比 p83 低 2.1 s（⇒ 噪音主導，overhead 可忽略）。**輸出 byte-identical（frames/mp4/wav/previews sha 全同）→ profiling 唔影響計算/輸出/parity。**
- **parity**：本階段 outputs 同 p83 完全一樣 → p83 的 parity 結論（video pixels relL2 0.0387／cos 0.9994 的 gold gate 來自 Phase 50；本階段冇 124f gold 可即時 compare；frames vs p11 res8 的 cross-anchor 0.0674 參考仍然係 cross-anchor）**不變**。

### 3.5 gates / health

- gate.log（before 18:52:47Z / after 18:53:58Z）：resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3、avail 29,089→28,732 MiB、uptime 13:58→13:59（冇 reboot）、xpu-smi stats before util 0 / 58 W / 41 °C / 42 °C / 228 MiB；after util 0 / 62 W / 47 °C / 54 °C / 228 MiB；xpu-smi ps nodata=1；leftover p84 python=0；**GATE PASS**。
- 收尾（18:55:12Z / 02:55 CST，up 14:01，冇 reboot）：resets 0 / oops 0 / oom 0 / zombies 0 / healthy 3 / util 0 / 59 W / 43/44 °C / GPU mem 228 MiB idle / avail 29,079 MiB / leftover 0 / ps nodata=1（`samples/p84_vae_inner/logs/p84_health_final.out`）。
- 安全：單 process（p11_run.py 一個 process，冇 p10 handle）；timeout 900 s INT＋45 s grace（實際 wall 68.86 s）；單一 xpu-smi 2 s sampler＋2 s host MemAvailable sampler（31/36 samples）；VRAM < 28 GiB 全程（max 6,296）；host RAM headroom（avail min 25,769）；owner／系統／容器冇改；`P10_VAE_*`／`R9700_VAE_PROFILE` 全 unset。**0 事故、0 retry、0 segfault/timeout/reset/Oops/OOM/SSH hang**；B70 仍然開機、GPU idle、owner healthy 3。

---

## 4. 限制 / 注意

1. **profiling helper 的 `total_s`/event `t_ms` bug（已修 copy；唔再重跑）**：`p84_prof.run_section()` 用 `time.perf_counter() − Prof.t0`，但 `Prof.t0` 係 `perf_counter_ns()`（int ns）→ 成個 `p11_run_vae_stage total=−5.03e13 s`、event t_ms 為大負數（run.log 可見到）；**所有 `[p84-prof]   {…}` 的 per-span `total_ms`/`n` 係正確**（都是同一個 ns clock 在 `Prof.add` 內計）。修法：`tot = time.perf_counter() − t0/1e9`（phase84 patches 內的 copy 已改，md5 e3dddddd… 已包含；run 用嘅 tree copy 是修正前，但只影響那一行 summary）。**冇重跑**（單次 GPU run 規則）。
2. **span 係 CPU-side enqueue wall（除 decode 整體）**：因為唔開 `P84_PROF_SYNC`（會改 async pipeline），所有 sub-span（tiled_decode 4.146、vu.forward 4.063 等）量的是「Python/torch 返回前 CPU 已花的時間」＝ launch/enqueue + 少量同步；**device 執行時間唔可以從呢個 run 直接切出**（只能由 overall decode 55.417 − CPU 4.146 ≈ 50.9 s 推「device async」）。要真正 per-op device time：Phase 85 開 `P84_PROF_TORCH=1`（CPU-side torch profiler，`self_cpu_time_total` 可看 Python/torch op）或 `P84_PROF_SYNC=1`（會加 sync，時間會升，唔係 free），或 `torch.xpu` profiler/**`xpu-smi`/L0 trace**（但唔係 per-op）。本次啲「device 時間」係由 difference 推。
3. **audio / mux 的 sub-span 有限**：audio VAE（`MiniMaxH3AudioVAE`，唔係 MiniMaxH3VideoVAE）只量到 `t3.audio_vae_decode_full` 1.816 s 整體；冇逐 op。mux 只有 video loop/audio encode/close 3 段（PyAV 內部 H.264 encode vs mux 未拆）。
4. **vendor snapshot 係 read-only copy**：`/tmp/xuan-xpu-p84/vendor_snapshot/ComfyUI`（808 MB，excl `__pycache__`）md5 == owner source md5 → 同 owner tree 一樣的 Python 行為；owner tree 原檔僅讀唔改。Profiling hooks 用 monkey-patch，唔改 vendor 的檔案（因此 hash 對得上）。**注意：snapshot 係 copy，所以 `P84_VENDOR` 只在這個 run 用；原本 default VENDOR 仍係 owner path。**
5. **same-run 的 `t3.sys_path_comfy_import` 1.830 s**：係 `sys.path.insert` + `import comfy.sd/utils/model_management`（唔包 torch import，torch 係 p11_run.py 開頭已 import，屬於 wall−timings 1.281 s）；兩者相加 ≈ 3.1 s 的「process 起動＋comfy 初始化」係 M1.4 gap 的一部分（Phase 83 已講 process 起動 1.343 s；本階段再拆出 comfy import 1.830 s）。
6. **10.09/10.52 的定義**：本階段用 timings-internal gap 8.452 s（同 Phase 52 warm01 的 8.470 一致）；「stage-wall-level gap」（wall − (decode+audio+mux)）＝ 68.860 − 58.934 = 9.926 s。M1.4 Roadmap 的「10.09」係約數（用 Phase 52 的 3 個數 vs 69.05），不是同一個定義。
7. **M1.4 的 bot-2 patches 唔適用（重申）**：全部針對 `xpu-vae-perf-opt`（`vae_perf_opt.cpp` 的 `format_tag::any`）、`src/codecs/video_vae/video_vae_gpu.cpp`（`P10_VAE_TILE_SIZE`/VRAM fail-closed）、`p11_run.py`（`setdefault 0`）— 係 **HIP-vocab C++ stack**（Phase 29 standalone 274.85 s path）；**Phase-52/83/84 的 vendor ComfyUI Python path 唔會讀呢啲 env**。本階段**未 apply/未 compile/未 run**；佢們的設計（tile 512/768、ndhwc、audio/mux overlap）若要在 vendor path 做，要重新設計成 vendor-compatible（例如 `preferred_decode_tile`（vendor sd.py 有 `prefers_tile`/`preferred_decode_tile` 機制）+ `tile_size`/`tile_overlap_min` 參數；但 `MiniMaxH3VideoVAE` 係 `comfy.sd.VAE` 建的，可用 wrapper 改 default 或 monkey-patch `split_tiles`）— 見 §7。
8. **冇 build／冇 ASan**：純 Python runner 改動（冇新 C++ 碼）→ 冇 build rc/errors/warnings/md5；`build/libp10dit.so` md5 7451dda5… 唔變（`--stage vae` 唔 load）；冇 ASan preflight。
9. **parity**：本階段冇 124f gold frames；但 p84 outputs 同 p83 **byte-identical**（frames/mp4/wav/previews sha256 全部相同）→ 對「profiling 唔改輸出」係直接證據；gold parity（Phase 50：video pixels relL2 0.0387／cos 0.9994）本階段無新證據亦無退化證據。
10. **B70 health**：全程 resets 0→0、Oops 0→0、OOM 0→0、zombies 0→0、healthy 3→3、xpu-smi ps nodata=1；GPU 回 idle 228 MiB；owner containers 全部 healthy；未改 owner／`~/h3-intel`／系統套件／模型；B70 保持開機（uptime 14:01、冇 reboot）；`/tmp/xuan-xpu-p84` 保留（1.4 GB）；p83/p82/p81/p75… 保留未改。**未 commit。**

---

## 5. 檔案 / 交接

- `XPU_PORT_PHASE84.md`（本檔）。
- `xpu/phase84/patches/`：
  - `README.md`、`p84_NOTES.md`（tree 內容／env knobs／span 清單／bug 說明／safety）；
  - `p84_prof.py`（md5 **e3dddddd…**，no-op；已含 run_section 的 clock 修正）、`p84_prof_impl.py`（md5 **dbd428e9…**，active；含 install_vendor_hooks/install_module_hooks/torch_prof_cm/prof_env/P84_OPT names）、`p84_patch_p11.py`（md5 **56fe7db2…**，patcher；`--check` 可驗）、`p84_p11_run_py.diff`（md5 **49cc6c21…**，212 lines，orig 5e63083b… → instrumented 4954a0ad…）。
- `samples/p84_vae_inner/`：
  - `README.md`；`scripts/p84_run_vae.sh`（md5 247e6f80…）、`scripts/p82_mon_summ.py`；
  - `logs/run.log`（[orch] + [p84-prof] + P84_PROF line）、`gate.log`、`env_snapshot.txt`、`mon_summary.json`、`rc.txt`、`wall.txt`、`out_sha256_and_timings.txt`、`p84_health_baseline.out`、`p84_health_final.out`。
  - 大檔（frames_uint8.npy 383,975,552 B、mp4 5,429,415 B、wav 662,444 B、preview×5）留 B70 `/tmp/xuan-xpu-p84/runs/p84_vae_profile_default_124f/out/`（唔入 samples/git）。
- B70 `/tmp/xuan-xpu-p84` 保留（1.4 GB，含 `vendor_snapshot/ComfyUI` 808 MB）；`/tmp/xuan-xpu-p83`、`p82`、`p81`、`p75`… 保留未改；`/tmp/xuan-xpu-p84/runs/p84_vae_profile_default_124f/` 係唯一新 run。
- **Phase 85 建議（M1.4 真正的優化；先做最安全、回報最高）：見 §7。**

---

## 6. 附錄：對照/引用

- Phase 52 VAE stage 定義：`XPU_PORT_PHASE52.md` §3.1（port warm 69.047 s：55.537／1.793／1.936；cold 71.205：55.540／1.806／1.992）、`samples/p52_omni_bench/results/port/run_port_res8_port_warm01.json`（vae_stage_wall_s 69.047、vae_stage_total_s 67.73581790924072）。
- Phase 83（本階段基準）：`XPU_PORT_PHASE83.md` §3.1/§3.2/§3.4、`samples/p83_vae_profile/`（run.log、timings_vae.json、mon_summary.json、sha256sums.txt）；p83 run 的輸出 sha（3a4c13da…/d5bb3569…/75ce3e6a…/previews）。
- Phase 11（舊 anchor，不同 latents b6dc3a79…）：`samples/p11_1344x768_124f/res8/timings_vae.json`（55.3717／1.7838／1.8118／67.9604）。
- Phase 29 standalone fast path（HIP-vocab，不同 stack）：`XPU_PORT_PHASE29.md`（274.85 s、196 tiles、1.40 s/tile、seq 1797、VRAM ~17.6 GiB）。
- Phase 15/37 VAE gold parity（非 Phase-52 path）：`samples/p15_vae_decode/parity_summary.json`（124f 1344×768 full decode relL2 0.0002321、maxabs 0.001922、finite）、`samples/p37_vae_decoder_parity/parity_matrix.json`（fast vs gold 2.4e-3 級；base vs gold 2.3e-4 級）。
- Phase 50 gold parity（video pixels relL2 0.0387／cos 0.9994，end-to-end，非 VAE 單項；本階段冇重測）：`XPU_PORT_PHASE50.md`。
- 外鄉人 M1.4：`/home/node/.orca/bots/bot-2/M14-VAE-DECODE-NOTES.md`（item 230）、`M14-VAE-IMPLEMENTATION-NOTES.md`、`m14_patch/patches/*`（未 apply；HIP-vocab stack）。
- vendor 路徑（唯讀）：`/home/imbelliz/h3-intel/vendor/ComfyUI/comfy/sd.py`（VAE.decode）、`comfy/ldm/minimax/vae.py`（MiniMaxH3VideoVAE.decode/decode_temporal/tiled_decode/_decode_tile_row/_adaptive_decode/split_tiles/blend/_decode_pixels/_finalize_pixels；`comfy_prefers_tile`/`preferred_decode_tile` 機制、`tile_size=256`、`tile_overlap_min=64`、`tokens_chunk_size=5`、`token_drop=3`、`token_overlap=2`、`clip_length=17`）。
- 本階段 run artifacts（B70）：`/tmp/xuan-xpu-p84/runs/p84_vae_profile_default_124f/`（out/、run.log、gate.log、env_snapshot.txt、mon.log、host_mem.log、mon_summary.json、rc.txt、wall.txt）。
- 本階段 patches（B70）：`/tmp/xuan-xpu-p84/work/xpu/phase11/{p84_prof.py,p84_prof_impl.py,p11_run.py,p11_run.py.p84.orig}`、`/tmp/xuan-xpu-p84/{p84_patch_p11.py,p84_p11_run_py.diff,p84_run_vae.sh}`、`/tmp/xuan-xpu-p84/vendor_snapshot/ComfyUI/`（唯讀 copy）。

---

## 7. 下一步 Phase 85：具體可落地優化排序與預期節省

**先講結論：decode 55.4 s 係 device-bound（92.5 %），唔可以靠 Python 改動省；最安全、回報最高的是 host-side gap 的 8.45 s（其中 np.save 4.76 + previews 1.09 + comfy import 1.83 + frames→uint8 0.38）。** 依「最安全 → 回報」排序：

1. **（最安全、現在可做；~4–6 s，估）host-side 並行/重排（純 Python，唔改 math/tensor，唔改 vendor）**：
   - **np.save 4.761 s**：Phase 85 `P84_OPT=save_thread`：`fr` 完成後在 background thread 寫 `frames_uint8.npy`（thread 有 GIL 但 np 釋放 GIL；磁碟 384 MB 80.7 MB/s 懷疑係 host 磁碟慢，可能 4.7 s 唔會縮小但可與 mux 重疊）；或用 raw `.tofile()` 代替 `np.save`（避免 header 以外同 copy；`fr.numpy()` 已 contiguous，`tofile` 直接 write，少一次 header+temp；大概省唔到大量）；**要 Phase 85 一次 run 量**（1 toggle at a time）。
   - **previews 1.089 s**：Phase 85 `P84_OPT=previews_thread` 或 `previews_lazy`：previews 同 mux 並行（thread），或 defer 到最後（PNG 壓縮 pure-Python/PIL 有 GIL，但 PIL encoder 會釋放 GIL）；**預期省 1.0–1.1 s**。
   - **frames→uint8 0.377 s**：Phase 85 `P84_OPT=frames_sync`/chunked：`(frames.clamp(0,1)*255).round().to(uint8)` 可以 chunk（例如每 31 frame）以減少 peak（1.5 GB f32 → 384 MB uint8）；唔省時間，但可與 audio load overlap。
   - **audio VAE（load 0.078 + decode 1.816 s）**：Phase 85 `P84_OPT=audio_thread`：audio decode 同 mux 並行（PyAV 係 CPU、audio VAE 係 XPU；單 queue 順序問題：直接單 process 內二支 thread，XPU queue 係 in-order → 可能要 audio 完了才 mux 完；**預期省 ~1.8 s**（audio 同 mux 重疊：mux 主要係 H.264 encode 係 CPU，可以並行）。
   - **mux 1.701 s（video loop 1.656）**：Phase 85 `P84_OPT=mux_thread`：mux 在 background thread（同 frames_u8 完成後立即啟動），main thread 等 audio decode/join；或 **`P84_OPT=save_contig`**：`fr[i].numpy()` 無需 `np.ascontiguousarray`（fr[i] 已是 C-contig row）→ 省一次 copy（~0.1–0.3 s 估）。
   - **comfy import 1.830 s**：Phase 85 可將 `import comfy.sd` 既 lazy import 或「先 load 後 print」→ 唔係算數；比較實際係 **process 重排**（把 comfy import 同 audio load 並行，或者改成 `from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE` + `comfy.sd.VAE` 精簡 import；但要小心 `VAE` 類建構依賴 `comfy.utils`/`model_management` 好多模組）。**最安全是 keep as-is；estimated ~1.0–1.8 s 如可 lazy**。
   - **安全開關**：`P84_OPT`（Phase 85 新加，default empty）；每個 toggle 單獨一次 gated run（一次一個 toggle），fail-closed（例外/輸出唔同即 fallback）；**byte-identical 輸出或 parity 不變才保留**（先驗 sha256 同 p84/p83 的 mp4/wav/frames/previews 比；如果 XOR delays preview 順序唔會改 bytes 因為 PNG 內容不變、順序唔影響 sha）。
   - **預期總省（host-side，最保守）**：previews 1.0 + audio overlap 1.8 + mux/save 重疊 1.7 + frames chunk 0.3 + save_thread 4.7（部分重疊）≈ **4–8 s**；**realistic 5–7 s**（受 GIL/磁碟/序列化限制，要 Phase 85 用 gated run 量；唔可以一次過開全部，要分開量）。

2. **（medium、需 vendor-compatible hook；expected 大，但要驗 parity/VRAM）解碼 device 工作優化（vendor `MiniMaxH3VideoVAE`）**：
   - **tile 尺寸（256→512/768 等）**：vendor `MiniMaxH3VideoVAE.__init__` 的 `tile_size`/`tile_overlap_min` 是建構參數（`comfy.sd.VAE(...)` 內 hard-code default 256/64）→ Phase 85 可在 `comfy.sd.VAE` 建好 `first_stage_model` 之後 monkey-patch `vvae.first_stage_model.tile_size = 512`（`split_tiles` 用 `self.tile_size`）→ 512: 1344/512 → N=3? 要算；768: 42 tiles vs 196（4.7× fewer tiles、overlap 重算大幅減）。**要量**：device time、VRAM（可能 512/768 的 tile activation 大升；需在 28 GiB budget 內）、parity（blend weights 變 → 同 256 唔再 bit-identical；要 relL2 vs gold 或 vs 256 tile baseline）。**預期 device 時間部分可減（tiles 少、overlap 少）**；從 55.4 s 的 196 tile 每 tile ~0.28 s（device）→ 42 tile 可望 ~0.28×42≈12 s（極樂觀，實際每個較大 tile 成本升）→ **估省 10–25 s（要量，唔可以樂觀當實）**。**風險：VRAM 峰值、parity、`_tile_bounded_shape`/`comfy_prefers_tile` 的 memory_used 估算。**
   - **`preferred_decode_tile`/`prefers_tile`**：vendor `sd.py` 的 `self.handles_tiling=True` 路徑有 `prefers_tile = getattr(first_stage_model, "preferred_decode_tile", None)`；`MiniMaxH3VideoVAE` 冇定義 `preferred_decode_tile` → 有 API 可以加 property（但係 vendor 檔案，唯讀 → 用 subclass 或 monkey-patch instance）→ 又係 Phase 85 wrapper 可做。
   - **format / ndhwc**：vendor VAE 用 torch/F.conv3d（XPU oneDNN）冇 `format_tag` 控制；`_kitchen_ndhwc` 只在 CUDA/HIP（`x.is_cuda`）→ 喺 XPU 唔會開 NDHWC（`_kitchen_ndhwc` return False）→ **worktree 的 `P10_VAE_CONV3D_ANY` 對 vendor path 無效**；要有 C++/oneDNN 快路（見 3）才可做 ndhwc。
   - **GN+SiLU fusion**：vendor `CausalConv3d.forward` 的 `pre_norm` 會 `F.silu(pre_norm(x), inplace=True)`、`F.pad` — 都係 torch；可以 vendor wrapper `TemporalIsolatedGroupNorm`/`CausalConv3d` 換成 fused op（但個 fusion kernel 要另外 build → 超出本階段）。
   - 以上數字**都要 Phase 85 一次 gated run 一個 toggle 驗**（timeout 900 s、單 process、VRAM<28 GiB、parity）。

3. **（大改、另立 milestone；要重新 build/整合）C++/oneDNN VAE 路徑**：
   - worktree `src/codecs/video_vae`（HIP-vocab）＋ `xpu-vae-perf-opt`（oneDNN conv3d）＋ 外鄉人 M1.4 patches（`P10_VAE_CONV3D_ANY`/`P10_VAE_TILE_SIZE`）— 係另一條 stack（Phase 29 standalone 274.85 s vs Phase 52 vendor 55.37 s，**唔係同一個實作**）；要拿到 55→48 s 的 15–22 s 要由 vendor-compatible path 做（tile/format/overlap）或者將 `xpu-vae-perf-opt` 真正接到 `p11_run.py --stage vae`（要 build 新 lib、ASan preflight、kernel WI ≤ 98,304、SLM ≤ 131,072 B、VRAM budget、parity）→ **Phase 85 唔應直接 apply bot-2 patches**（會 white work：Phase-52 path 唔會用佢哋）。
   - 若真要 C++ path：先拿一個 124f gold reference（Phase 50 的 relL2 0.0387／cos 0.9994 是否 vendor 自己的 gold？要查 Phase 50 用的 gold 來源；或者 Phase 15 的 124f 1344×768 gold decode）→ 否則 parity gate 冇錨。

4. **Roadmap M1.4 目標對齊**：目標 VAE stage ≤48–54 s（from 69.05）。目前 67.58（p84）/69.62（p83）。**要達到 48–54 s，需要（2）的 tile/format 或（3）的 C++ path**（因為 decode 55.4 s 的 92.5 % 係 device 時間，host-side 最多 ~7 s）；**Phase 85 先做（1）的 host-side（安全、~5–7 s、可即時量），Phase 86 再冒險（2）**；如果（2）證實 device 時間唔減（曲線唔線性），才評估（3）另立 milestone。

**Phase 85 次序（建議）**：
- 85a：`P84_OPT` host-side 單 toggle 一次 gated run 每個（previews_thread、audio_thread、save_thread、mux_thread、save_contig；5 個 run？—— 規則「一次 gated run / 單 shape」每 phase？可能要 Phase 85 定義清楚，每個 toggle 一次 run、fail-closed、無 retry）；先做最保守 `previews_thread`＋`audio_thread`（唔改 bytes、只改順序/thread）；量 wall/timings/gap/VRAM；同 p84 比較 sha 確認 byte-identical。
- 85b：`P84_OPT=save_thread`/`mux_thread`（要小心 GIL/磁碟，可能要 `np.memmap` 或 raw tofile）；量。
- 85c：vendor tile size（`tile_size=512` 一個 run，量 VRAM/時間/parity vs 256 baseline；唔 union `P84_OPT`）→ 如果 time↓ and VRAM<28 GiB and parity relL2 可接受 → 再 768。
- 85d：`P84_PROF_TORCH=1`/`P84_PROF_SYNC=1` profile run（可選，要接受 sync 版的時間變慢）以確認 device-side per-op 分佈；或者用 C++ path 的 `R9700_VAE_PROFILE`（只有 HIP-vocab，唔係 vendor）。

**安全規則（Phase 85 沿用）**：單 process/queue/handle、timeout 900 s INT＋45 s grace、VRAM<28 GiB、host RAM headroom、resets 0→0/Oops/OOM/zombies 0→0、任何 fail/timeout/segfault/reset 立即停手不 retry、不改 owner/系統/容器、不 commit；任何 kernel launch ≤98,304 WI、SLM ≤131,072 B（如走 C++ path 才適用）。
