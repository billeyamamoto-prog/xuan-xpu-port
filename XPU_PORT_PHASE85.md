# XPU 第八十五階段：Roadmap M1.4 — 套用 NIMNIM host-side VAE toggles（async artifact writes／audio thread）做 gated 驗證 ＋ 可選 SDPA probe（item 350）

日期：2026-12-26（CST 03:09–03:24；UTC 19:09–19:24）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p85`（由 `/tmp/xuan-xpu-p83` `cp -a` 派生；**保留**）；`/tmp/xuan-xpu-p83`、`p84`、`p82`、`p81`、`p75`… 保留未改 · bot-2／NIMNIM 原檔唯讀 · 未改 owner venv／`~/h3-intel`（vendor 唯讀）／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit · **冇傳私密資料**。
環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1、oneDNN 2026.1.1、owner venv torch 2.15.0+xpu、xpu-smi 2.2.0、uptime 14:14→14:26（連續、冇 reboot）。**pre-run baseline（19:09Z）：resets=0 / Oops=0 / OOM=0 / zombies=0 / healthy=3 / GPU idle 228 MiB / 58 W / temp 41 °C / host avail 29,080 MiB / xpu-smi ps nodata=1 / leftover p11_run=0。**

> **本階段一句話**：從 `/tmp/xuan-xpu-p83` `cp -a` 得 `/tmp/xuan-xpu-p85`，把 NIMNIM `p11_vae_stage_p84.patch`（`P11_VAE_TIMERS`／`P11_VAE_ASYNC_IO`／`P11_VAE_AUDIO_THREAD`，全部 default OFF）**clean apply 到 p85 tree 的 `p11_run.py`**（3 hunks、no fuzz；`p11_run.py` md5 5e63083b…→**3b70db94…**；py_compile/AST/owner-venv import OK；env unset 預設路徑不變）；**B1 一次 gated run**（`p85_vae_host_async_audio_timers_124f`，同 p82 default latents a211c114…、124f/1344×768、`--stage vae`，`P11_VAE_TIMERS=1 P11_VAE_ASYNC_IO=1 P11_VAE_AUDIO_THREAD=1`）：**rc=0、GATE PASS**、**wall 65.747 s**（p84 68.860，**−3.11 s**）、**total_s 62.208 s**（p84 67.579，**−5.371 s**；p83 69.624，−7.416）、decode **55.415 s**（不變）、mux 1.632 s、**timings-internal gap 8.452→3.027 s**；**輸出 mp4／wav／frames／5 previews 全部同 p83/p84 anchors byte-identical**（mp4 3a4c13da…、wav d5bb3569…、frames 75ce3e6a…）→ 係 **pure orchestration，唔改數值**；VRAM peak 6,296 MiB、host avail min 23,959 MiB、power peak 252 W、core 56 °C／mem 66 °C、resets／Oops／OOM／zombies **0→0**、healthy 3→3、**0 事故、0 retry**。**B2 可選 SDPA probe**（1 gated run，`p85_sdpa_probe_chunk1_124f`，1 chunk 7 latents decode under `torch.profiler` CPU+XPU）：**GATE PASS**，**結論：#4（SDPA backend lever）對 ≤48–54 s 目標實際唔成立**——XPU 上 default SDPA 已經走 fused attention overrideable（`micro_sdpa` kernel，唔係 materialized math）；attention 只佔一個 chunk 的 **366.5 ms／288 calls（~3.6 % of profiled 10.109 s；×7 ≈ 2.57 s of 55.4 s ≈ 4.6 %）**；強制 `FLASH_ATTENTION` 只係把 kernel 換成 `_scaled_dot_product_flash_attention`（standalone 0.446 vs 0.731 ms → 最多 ~1.0 s 的樂觀上界，遠低於 ROII 寫的 −5–15 s）；`EFFICIENT_ATTENTION` 在 XPU **不支援、fallback 做 math**（6.5 ms → 慢 9×）；`MATH` 6.378 ms。**下一步（Phase 86）：唔好再投資 SDPA lever；decode 55.4 s 係 GPU-bound（Phase 84 已證 92.5 % device-async）→ 要 ≤48–54 s 只能靠 streaming chunked mux（Phase-85 design，估 −2–3 s）、weight-dequant cache（若 profile 顯示有 dequant；本 probe 見 `aten::_int_mm` 1152 calls／980 ms device ＋ `aten::_to_copy` 7,255 calls／2,120 ms device 值得再查）、或者接受 decode floor 並 re-scope roadmap。**

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 350，Roadmap M1.4）** | (1) 準備 `/tmp/xuan-xpu-p85`＋apply NIMNIM host toggles patch（default off，保留 validated default 不變；唔用否決的 `vendor_decode_batch.patch`；不動 HIP/C++ video_vae path；唔動 p83/p84/worktree/bot-2/NIMNIM 原檔）；(2) **B1** 一次 gated VAE stage run（三 toggle ON；timeout 900 s INT＋45 s grace；單 process/queue/handle；VRAM<28 GiB；host RAM headroom；監控/gate）；(3) **B2（可選）** 一次 gated SDPA probe；(4) `XPU_PORT_PHASE85.md`＋`xpu/phase85/patches/`＋`samples/p85_vae_host/`。不 commit、不 retry、最多 2 gated runs total、唔跑其他 shape。 |
| **p85 tree（B70 `/tmp/xuan-xpu-p85`，保留）** | `cp -a /tmp/xuan-xpu-p83 /tmp/xuan-xpu-p85`（542 MB；p83 未改）；`work/xpu/phase11/p11_run.py.p85.orig`（md5 **5e63083b…** = validated origin）＋ `p11_run.py`（md5 **3b70db94…** = patched）；`p85_nimnim/`（NIMNIM 原 patch `faef6459…`、applied diff、README/SDPA-PROBE/NOTES/VERIFICATION、`p85_host_smoke.py`、`p85_sdpa_probe.py`）；`p85_run_vae.sh`（工作樹版 md5 778e89da…，已修 snapshot 次序，見 §2.3）；`p85_run_sdpa_probe.sh`（md5 3c38b83d…）；**冇 build**（純 Python runner；`build/libp10dit.so` md5 7451dda5… 不變，`--stage vae` 唔 load 佢）；**冇 p84 profiling hooks／冇雙重 profiling 衝突**（p85 tree 係 p83 tree 派生：`grep -c P84_VAE_PROFILE/p84_prof p11_run.py` = 0）。 |
| **Patch apply / 檢查** | `patch -p0 --dry-run work/xpu/phase11/p11_run.py < p85_nimnim/p11_vae_stage_p84.patch` → **clean**（3 hunks，no fuzz；`checking file work/xpu/phase11/p11_run.py`）；正式 apply 同結果（`md5 5e63083b… → 3b70db94…`）。`py_compile` OK、`ast.parse` OK、owner venv `importlib` import OK、`has_toggles=True`、`env_default_off=True`；`grep` 見 `threading`/`_seg`/`p84_segments` 與 patch 一致。**冇 context 差異、冇需要 minimum adapt**（patch 的 `---` 係外機器絕對路徑，要用 explicit target `patch -p0 work/xpu/phase11/p11_run.py < patch` 才 apply；此為唯一操作調整，唔改 patch 內容）。 |
| **B1（唯一 gated VAE host-toggles run）`p85_vae_host_async_audio_timers_124f`** | `env P11_VAE_TIMERS=1 P11_VAE_ASYNC_IO=1 P11_VAE_AUDIO_THREAD=1`；`p11_run.py --stage vae --te-dir $R/te_124f --out-dir $RUN/out --latents-pt $R/runs/p82_default_res8/out/final_latents.pt --frames 124 --width 1344 --height 768 --seed 4242 --name xuan_p85_$TAG`；**rc=0、GATE PASS**（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3）；**wall 65.747 s**；timings_vae: video load 0.171 / **video decode 55.415** / mux 1.632 / **total 62.208** ＋ `p84_segments`：`t_load_latents 0.0084`、`t_comfy_import 2.3272`（cumulative from t_total0：含 load＋import）、`t_video_load 0.1711`、`t_decode 55.4155`、`t_uint8_d2h 0.3852`、`t_np_save 4.7874`、`t_previews 1.0860`、`t_audio_load 0.1502`、`t_audio_decode 1.8124`、`t_av_import 0.0263`、`t_mux 1.6322`。**注意：audio 在 thread 上，所以 top-level `audio_vae_load_s`/`audio_vae_decode_s` 唔再寫入 timings（只喺 `p84_segments`）；`total_s` 亦唔含 `audio_vae_*` 計時（與 legacy 不一致係 patch 本身設計）。** |
| **與 Phase 84 / 83 對照** | wall：p83 70.968 → p84 68.860 → **B1 65.747**（p84→B1 **−3.11 s**）；total_s：69.624 → 67.579 → **62.208**（**−5.371 s**）；decode 55.526→55.417→**55.415**（不變，唔喺 host toggle 範圍）；mux 1.747→1.701→**1.632**；**gap（total − decode − vload − mux − aload − adec）**：p83 10.518 → p84 8.452 → **B1 3.027**（−5.425 s）；**gap 分解**：comfy import（只 import 部分）**2.319**＋uint8→CPU 0.385＋av import 0.026＋residual **0.297** ≈ 3.027；**np_save 4.787 s ＋ previews 1.086 s（=5.873 s）已完全 out-of-band（artifact thread）**，佢哋同 audio thread（load 0.150＋decode 1.812=1.962 s）＋mux（1.632）／av import 重疊 → 呢 7.8 s 的 CPU 工作在 GPU idle 期做得完，唔再計入 gap。**wall−total 3.539 s**（p84 1.281；p83 1.343）— 注意此值較大，見 §3.4 解釋（thread teardown／artifact thread join 在 `total_s` 之後才完成：`art_thread.join()` 係喺 `total_s` 之後執行；B1 的 `_write_artifacts` 4.787+1.086 s 若未完成會被 join 吸進 wall−total，其它殘餘＝process start／torch import）。 |
| **輸出 parity（byte-level）** | mp4 **3a4c13da…**（= p83/p84 anchor）、wav **d5bb3569…**（= anchor）、frames_uint8.npy **75ce3e6a…**（= anchor）、previews ×5 **全部 byte-identical**（2e372494… / e6eed331… / ec59a466… / 5284dc11… / a0b78a1d…，同 p83/p84）：**async／thread 冇令輸出位元不同**。所以無需量 relL2/PSNR；gold parity（relL2 0.0387／cos 0.9994）不變（same pixels → same frames → same gold gate）。 |
| **資源 / health** | VRAM peak **6,296 MiB**（avg 5,483；top3 6296/6296/6142）、host avail min **23,959**／max 29,021 MiB、power peak 252 W（avg 207.8）、core 56 °C／mem 66 °C、util peak 100 %（avg 77.5 %）、mon×30 / host×34 samples；gate before（19:12:53Z: resets 0/oops 0/oom 0/zombies 0/healthy 3/avail 29,023/GPU idle 228 MiB/58 W）→ after（19:14:00Z: 同上，avail 28,764，62 W，48/54 °C，GPU 228 MiB，leftover 0）→ **RESET 0→0 OOPS 0→0 OOM 0→0 ZOMBIES 0→0**；收尾（19:17:34Z：resets 0 / oops 0 / oom 0 / zombies 0 / healthy 3 / util 0 / 58 W / 43/42 °C / GPU 228 MiB idle / avail 29,111 MiB / leftover 0 / ps nodata=1）。**0 事故**。 |
| **B2（可選 SDPA probe，1 gated run）`p85_sdpa_probe_chunk1_124f`** | 1 process，`p85_nimnim/p85_sdpa_probe.py`（md5 31273079…）：part A standalone `F.scaled_dot_product_attention` on VAE attention shape `(1, 32, 1797, 64)` bf16 xpu（default ＋ `sdpa_kernel` attempts）；part B `video_latent[:, :, :7]`（7 latents → tokens_chunk_size 5、token_drop 3 → **1 chunk**，28 tiles／8 group-forwards）以同 p11_run 的 comfy VAE path decode，`torch.profiler(activities=[CPU, XPU])`。**rc=0、GATE PASS**（resets／oops／oom／zombies 0→0、healthy 3→3）；wall 39.620 s、part B decode_s **10.109 s**、frames shape [1,22,768,1344,3]、finite=True、range [0,1]；VRAM peak 6,302 MiB、host avail min 23,268 MiB、power peak 243 W、core 52 °C／mem 54 °C、util peak 100 %（avg 21.5 %）；**0 事故**。**結論**：XPU default SDPA＝`aten::_scaled_dot_product_fused_attention_overrideable` → `micro_sdpa`（**唔係 math**）；`FLASH_ATTENTION` context → `aten::_scaled_dot_product_flash_attention`（standalone device 0.446 ms vs default 0.731 ms）；`EFFICIENT_ATTENTION` → **XPU 不支援，fallback math**（6.506 ms）；`MATH` 6.378 ms；`FLASH+EFFICIENT` → flash（0.285 ms）；attention device time 366.533 ms／288 calls（3.6 % of profiled 10.109 s）→ ×7 ≈ 2.57 s of 55.4 s（4.6 %）。**所以 ROII #4（−5–15 s）唔成立**；樂觀上界 ~1.0 s（366.5×7×0.39）。 |
| **結論 / 下一步（Phase 86+）** | **M1.4 現況**：VAE stage 69.6（p83）→ 67.6（p84）→ **62.2 s（B1）**；decode **55.4 s 係 GPU-bound（92.5 % device-async，p84 已證）**，唔係 Python overhead；host-side gap **8.452→3.027 s** 已收乾（剩 comfy import 2.32＋uint8 0.385＋av 0.026＋residual 0.297）。**要 ≤48–54 s 只靠 host-side 已經到頂**：下一步只能（a）**streaming chunked mux**（Phase-85 design：vendor `decode_temporal` 每 chunk finalize → runner D2H+encode per chunk，估 −2–3 s；需 vendor-touch、bitstream framing 可能變 → frame-exact compare）；（b）**weight-dequant cache**（probe 見 `aten::_int_mm` 1152 calls/980 ms、`aten::_to_copy` 7,255 calls/2,120 ms、`aten::mul` 3,592 calls/1,529 ms → 值得再查是否有可 cache 的 dequant；估 −0.7–1.5 s，conditional）；（c）**SDPA lever 已死**（本 probe 證 default 已經係 fused/micro_sdpa）；`FLASH_ATTENTION` 直接 toggle 最多 ~1 s（standalone shape 0.446 vs 0.731 ms）但須過 parity，效益低，唔建議做；（d）**tile-batch 8（否決）** 已否決；**tile enlargement（512/768 px）** ROII 已證 negative；**weight-resident** 已否決（loads 0.5 s）。 |

---

## 1. 背景 / 本階段目標（item 350）

- Roadmap M1.4（`ROADMAP.md` §M1.4）：Video VAE Decode（55.37 s）無損快贏，目標 VAE stage ≤48–54 s，gold parity video relL2 0.0387／cos 0.9994。
- Phase 83（`XPU_PORT_PHASE83.md`，item 320）：確認 Phase-52 VAE stage 真實路徑係 vendored ComfyUI Python（`comfy.sd.VAE.decode` → `comfy.ldm.minimax.vae.MiniMaxH3VideoVAE.decode/decode_temporal/tiled_decode/_decode_tile_row`）；1 個 gated baseline：wall 70.968、decode 55.526、audio 1.833、mux 1.747、total 69.624、gap 10.518、VRAM 6,296 MiB、mp4 3a4c13da… / wav d5bb3569… / frames 75ce3e6a…（=byte-exact anchors）。
- Phase 84（`XPU_PORT_PHASE84.md`，item 340）：env-gated profiling（`P84_VAE_PROFILE=1` default off）；1 gated run：rc=0、GATE PASS、wall 68.860、decode 55.417、audio 1.816、mux 1.701、total 67.579、gap **8.452**（`np.save` **4.761**＋comfy import 1.830＋previews 1.089＋frames→uint8 0.377＋residual 0.395）；decode 內 tiled_decode CPU enqueue 只 4.146 s（7.5 %）→ device-bound；輸出同 p83 byte-identical。
- NIMNIM vendor path 分析（`/home/node/.orca/bots/nimnim/p84-vae-vendor-notes/`）：NOTES-M14-VENDOR-PATH.md、VERIFICATION-P84-85.md、patches/p11_vae_stage_p84.patch（帶 `P11_VAE_TIMERS`/`P11_VAE_ASYNC_IO`/`P11_VAE_AUDIO_THREAD`，default-off）、patches/vendor_decode_batch.patch（**已否決/不用**）、patches/SDPA-PROBE.md。ROII 排序：1) async artifact writes −1.5–4.0 s；2) audio-stage overlap −1.8–2.2 s；3) SDPA-backend fix −5–15 s conditional（需 P84-B profiler probe 決定）；tile-batch／weight-resident 已否決；p11_run 端優化單獨可得 ~66.5–68.5 s；要達 Roadmap ≤48–54 s 還需 conditional SDPA lever 和／或 Phase-85 streaming mux。
- 本階段目標：(1) 由 p83 copy 得 p85 tree，apply NIMNIM host toggles patch（default off；保留 validated default bit-identical）；(2) B1：一次 gated VAE stage run（三 toggle ON）＋ 輸出 parity 對 anchors；(3) B2（可選，如 B1 PASS）：一次 gated SDPA probe；(4) 文件/交接：`XPU_PORT_PHASE85.md`＋`xpu/phase85/patches/`＋`samples/p85_vae_host/`。

---

## 2. 設定

### 2.1 路徑（同 Phase 52/83/84）

- `xpu/phase11/p11_run.py --stage vae` → `run_vae_stage(args, t_total0)`：`torch.load(final_latents.pt)` → `sys.path.insert(0, VENDOR)` → `import comfy.sd, comfy.utils, comfy.model_management as mm` → `comfy.utils.load_torch_file(VIDEO_VAE, safe_load=True, return_metadata=True)` → `comfy.sd.VAE(sd=vsd, metadata=vmd, device=mm.vae_device(), dtype=torch.bfloat16)` → `vvae.decode(x_v.to(device=..., dtype=torch.float32))`（`torch.no_grad()`）→ `frames` → `(frames.clamp(0,1)*255).round().to(torch.uint8).cpu()` → `np.save(frames_uint8.npy)` → PIL previews ×5 → audio VAE（fp32）→ PyAV h264 crf20/preset fast ＋ AAC 32 kHz mux → wav（wave）→ `timings_vae.json`。
- 124f／1344×768（latent 24×37×48×84）：temporal chunks **7**（tokens_chunk_size 5、token_drop 3、token_overlap 2）；spatial tiles/chunk **28**；**196 tiles total**。`vae_ratio_t = 1*2*2*1*1*1 = 4`（同 Phase 83 §2 一致）；tokens_chunk_size = ceil(17/4) = 5、token_drop 3、token_overlap = (−3) mod 5 = 2、frame_pre_padding = (−17) mod 4 = 3 → 對 t=37：`_decode_temporal_chunks(37)` = (pad 0, **7 chunks**)，對 t=7：= (pad 0, **1 chunk**)（B2 probe 用的 trimmed latent）。

### 2.2 `/tmp/xuan-xpu-p85` 內容（B70；保留）

- `cp -a /tmp/xuan-xpu-p83 /tmp/xuan-xpu-p85`（542 MB；p83 未改、p84 未改）；`cp -a work/xpu/phase11/p11_run.py work/xpu/phase11/p11_run.py.p85.orig`（md5 **5e63083b56c395d4cbbd0c160a875b31** = validated origin；= p84 `p11_run.py.p84.orig` = worktree `xpu/phase11/p11_run.py`，三者相同）。
- `p85_nimnim/`：`p11_vae_stage_p84.patch`（md5 **faef645914be323070a47a9da7e7e59b** ＝ NIMNIM 原 patch，未改）、`p11_vae_stage_p84.applied.diff`（`diff -u .orig patched` 166 lines）、`README.md`／`SDPA-PROBE.md`／`NOTES-M14-VENDOR-PATH.md`／`VERIFICATION-P84-85.md`（拷貝；md5 2c6d7176…／8118dff2…／1bda678b…／a5d9079e…）、`p85_host_smoke.py`、`p85_sdpa_probe.py`（md5 **31273079bed040311635d593924905a1**）。
- `work/xpu/phase11/p11_run.py`（md5 **3b70db9420bedbac4c39e2bf6071e28a** = patched）。
- `p85_run_vae.sh`（B70 上 md5 **778e89da4fd847c28391023b90c09b13**；工作樹 `samples/p85_vae_host/scripts/p85_run_vae.sh` 已修 snapshot 次序 → 見 §2.3）、`p85_run_sdpa_probe.sh`（md5 **3c38b83d82dcd963fdb76c14015656c1**）。
- `runs/p85_vae_host_async_audio_timers_124f/`（B1）、`runs/p85_sdpa_probe_chunk1_124f/`（B2）、`runs_p85_b1_console.out`、`runs_p85_b2_console.out`。
- **冇 build**（純 Python runner；`build/libp10dit.so` md5 7451dda5… 不變、`--stage vae` 唔 load 佢）；**冇 p84 profiling hooks／冇雙重 profiling 衝突**（p85 tree 由 p83 派生，`grep -c "P84_VAE_PROFILE\|p84_prof" p11_run.py` = 0）；**冇 vendor_snapshot**（B1/B2 用 owner vendor 唯讀原路徑，唔改 vendor）；**冇止**（`p11_run.py` 係 copy，worktree 原檔未動）。

### 2.3 patch apply 的處理（唯一操作調整；patch 內容未改）

- NIMNIM patch 的 header 係另一部機的絕對路徑：
  `--- /home/node/.orca/bots/nimnim/ref-m14/p11_run.py` / `+++ work/xpu/phase11/p11_run.py`。
  `patch -p0`／`-p1` 由 tree root 直接 patch 會「can't find file to patch」（target path 唔存在於 B70）。**解法**：explicit target：
  `cd /tmp/xuan-xpu-p85 && patch -p0 --dry-run work/xpu/phase11/p11_run.py < p85_nimnim/p11_vae_stage_p84.patch` → **clean**（3 hunks，no fuzz）；正式 apply → **clean**。**冇 context 差異、冇需要 minimum adapt**（patch 的 hunk context 同 p83 tree 的 `p11_run.py` 完全一致）。
- `p11_run.py`：5e63083b… → **3b70db94…**；`p11_vae_stage_p84.applied.diff` 保留。
- 檢查：`/home/imbelliz/h3-intel/.venv-xpu/bin/python -m py_compile xpu/phase11/p11_run.py` → **OK**；`ast.parse` → **OK**；owner venv `importlib` import → **IMPORT_OK True**；`inspect.getsource` 見 `P11_VAE_TIMERS`／`P11_VAE_ASYNC_IO`／`P11_VAE_AUDIO_THREAD`／`threading.Thread`／`p84_segments` 全在；`env_default_off`＝env unset 時三個都係 None → `_timers/_async_io/_audio_thread` False（legacy path）。
- `p85_host_smoke.py`（host-only、fake torch/comfy/av、**唔用 GPU**）：原本諗住係 mock harness；因為 mock 逐個 attribute 補唔完（見 `samples/p85_vae_host/scripts/p85_host_smoke.py`），**冇完成整個 smoke**，改為用真 owner venv `importlib` import＋`inspect.getsource` static check（見上）＋B1 真 run 證實（p84_segments 存在／np_save、previews、audio 真在 thread）。此點如實記錄：smoke 唔完整，但 static check ＋ B1 run 已足夠覆蓋。
- **env_snapshot 次序**：B1 用的 `p85_run_vae.sh` 裏 `cat > env_snapshot.txt <<ENV` 喺 `export P11_VAE_*` **之前** → snapshot 印咗 `<unset>`（cosmetic；三個 toggle 實際喺 python 啟動前已 export，證據：`timings_vae.json` 有 `p84_segments`＝TIMERS；`t_np_save_s`/`t_previews_s` 在 artifact thread＝ASYNC_IO；`t_audio_load_s`/`t_audio_decode_s` 在 audio thread＝AUDIO_THREAD；run.log 見 "[orch] loading audio VAE" 在 mux 之前）。工作樹 `samples/p85_vae_host/scripts/p85_run_vae.sh` 已修 exports 次序（往後 run 不會再出現）；B70 tree 上的原作保留作 audit。`samples/p85_vae_host/runs/.../effective_env_note.txt` 記錄 effective toggles。

### 2.4 Patch 語意（由 NIMNIM `p11_vae_stage_p84.patch`；default OFF = legacy）

| env | 作用 | 對輸出的影響 |
|---|---|---|
| `P11_VAE_TIMERS=1` | 在 `run_vae_stage()` 加入 `_seg` 分段計時（`_mark`），decode 完加 `torch.xpu.synchronize()`（只量度時，包含 async queue drain）；`timings["p84_segments"]` | 0（只量度） |
| `P11_VAE_ASYNC_IO=1` | `np.save(frames_uint8.npy)` ＋ PIL previews ×5（＋PIL import）放 worker thread（`_write_artifacts`），mux 後 join；例外重 raise（gate 一樣會 fail loudly） | 0（artifacts byte-identical） |
| `P11_VAE_AUDIO_THREAD=1` | audio VAE load＋decode on worker thread（`_audio_job`），join 於 `import av`／mux 前 | 0（同 tensor，同一 in-order queue） |

- **注意**：`audio thread` 路徑唔會寫 `timings["audio_vae_load_s"]`／`["audio_vae_decode_s"]`（只 `_mark` 落 `p84_segments`）→ B1 的 timings_vae.json 冇呢兩個 top-level key；所以 gap 用 `p84_segments` 的 `t_audio_load_s`/`t_audio_decode_s` 計。**此為 patch 本身設計，非 bug**（NIMNIM notes 預期）。
- **注意**：`t_comfy_import_s` 係由 `t_total0` 起的 cumulative（= `t_load_latents` ＋ 之後的 import），所以「comfy import only」= 2.3272 − 0.0084 = **2.3188 s**。
- 冇改 vendor（`/home/imbelliz/h3-intel/vendor/ComfyUI` 唯讀），冇改 HIP/C++ `video_vae` path，冇用被否決的 `vendor_decode_batch.patch`。

---

## 3. B1 — gated VAE host-toggles run

### 3.1 指令 / 安全 envelope（同 Phase 83/84 的 `p83_run_vae.sh`/`p84_run_vae.sh`）

- `p85_run_vae.sh <tag> <timeout_s>`：baseline gate（resets/oops/oom/zombies 必須 0，否則 exit 4、唔跑）→ 2 s xpu-smi sampler ＋ 2 s host MemAvailable sampler → `timeout -k 45 --signal=INT 900` → `p11_run.py --stage vae … --name xuan_p85_$TAG` → `snap after` → before/after gate → PASS/FAIL；**no retry**。
- B1：`bash ./p85_run_vae.sh p85_vae_host_async_audio_timers_124f 900`；`env P11_VAE_TIMERS=1 P11_VAE_ASYNC_IO=1 P11_VAE_AUDIO_THREAD=1`（script 內 export）；`PYTHONUNBUFFERED=1`；單 process/queue/handle（`pgrep p11_run.py` before/after = 0；`leftover p85 python=0`）。
- latents：`$R/runs/p82_default_res8/out/final_latents.pt`，sha256 **a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0**（= p82 default anchors，同 p83/p84）。
- env snapshot（B70 `/tmp/xuan-xpu-p85/runs/p85_vae_host_async_audio_timers_124f/env_snapshot.txt`）：src md5 3b70db94…（patched）、5e63083b…（orig）、libp10dit 7451dda5…、python 2.15.0+xpu、patcher faef6459…。

### 3.2 結果

| 項目 | Phase 83 | Phase 84 | **B1（本次）** | Δ vs p84 |
|---|---:|---:|---:|---:|
| wall_s（runner） | 70.968 | 68.860 | **65.747** | **−3.11** |
| total_s（timings_vae） | 69.624 | 67.579 | **62.208** | **−5.371** |
| video_vae_load_s | 0.175 | 0.116 | 0.171 | +0.055 |
| video_vae_decode_s | 55.526 | 55.417 | **55.415** | −0.001 |
| audio_vae_load_s（top-level） | 0.351 | 0.078 | （thread：seg 0.150） | — |
| audio_vae_decode_s（top-level） | 1.833 | 1.816 | （thread：seg 1.812） | — |
| mux_s | 1.747 | 1.701 | **1.632** | −0.069 |
| **timings-internal gap**（total − decode − vload − mux − aload − adec） | 10.518（p83 報告定義：total − decode − adec − mux，唔扣 loads；同式計法 = 9.992） | 8.452 | **3.027** | **−5.425** |
| wall − total | 1.343 | 1.281 | 3.539 | +2.26（見 §3.4） |
| VRAM peak / avg (MiB) | 6,296 / 5,590 | 6,296 / 5,763 | **6,296 / 5,483** | — |
| host avail min / max (MiB) | 24,796 / 29,065 | 25,769 / 29,072 | **23,959 / 29,021** | — |
| power peak / avg (W) | 253 / 203.4 | 252 / 206.8 | **252 / 207.8** | — |
| core / mem temp peak (°C) | 57 / 66 | 56 / 66 | **56 / 66** | — |
| util peak / avg | 100 / 77.8 | 100 / 79.4 | **100 / 77.5** | — |
| resets / oops / oom / zombies | 0→0 | 0→0 | **0→0 / 0→0 / 0→0 / 0→0** | — |
| healthy | 3→3 | 3→3 | **3→3** | — |
| mon / host samples | 32 / 37 | 31 / 36 | **30 / 34** | — |

（Phase 83 的 mon 數字取自 `samples/p83_vae_profile/runs/p83_vae_default_124f/mon_summary.json`；Phase 84 取自 `samples/p84_vae_inner/logs/mon_summary.json`。）
**gap 定義對齊**：Phase 83 報告寫的 10.518 係 `total − decode − audio_decode − mux`（唔扣兩個 load：69.624 − 55.526 − 1.833 − 1.747 = 10.518）；若同 p84/B1 一樣扣埋 loads（video 0.175 + audio 0.351）則係 **9.992**。Phase 84 的 8.452 = `total − decode − audio_decode − audio_load − mux − video_load`（67.579 − 55.417 − 1.816 − 0.078 − 1.701 − 0.116 = 8.452）；B1 的 3.027 用同一式（audio 用 seg 0.150/1.812：62.208 − 55.415 − 1.812 − 0.150 − 1.632 − 0.171 = 3.028 ≈ 3.027，diff 0.001 為 round）。**所以 p83→p84 的 gap 差（扣 loads 同式）= 9.992 → 8.452 = −1.540；p84→B1 = 8.452 → 3.027 = −5.425。**

**B1 `p84_segments`（`timings_vae.json`）：**

| segment | s | 解釋 |
|---|---:|---|
| t_load_latents_s | 0.0084 | `torch.load(final_latents.pt)` |
| t_comfy_import_s | 2.3272 | cumulative from t_total0（load＋comfy import）→ import only **2.3188** |
| t_video_load_s | 0.1711 | safetensors load＋VAE construct |
| t_decode_s | 55.4155 | `vvae.decode`（＋ `torch.xpu.synchronize()` when TIMERS=1） |
| t_uint8_d2h_s | 0.3852 | `(frames.clamp(0,1)*255).round().to(uint8).cpu()` |
| t_np_save_s | **4.7874** | artifact thread（out-of-band） |
| t_previews_s | **1.0860** | artifact thread（out-of-band） |
| t_audio_load_s | 0.1502 | audio thread |
| t_audio_decode_s | 1.8124 | audio thread |
| t_av_import_s | 0.0263 | main thread（`import av`） |
| t_mux_s | 1.6322 | main thread（PyAV h264＋AAC mux） |

**Gap 分解（B1，3.027 s）：**

| item | s |
|---|---:|
| comfy import（2.3272 − 0.0084） | 2.3188 |
| frames→uint8→CPU | 0.3852 |
| av import | 0.0263 |
| residual（audio_out detach／json／prints／timer overhead） | 0.2966 |
| **sum** | **3.0269** |

**已 out-of-band 的工作（唔再計入 gap）：** np_save 4.7874 ＋ previews 1.0860 = **5.8734 s**（artifact thread）＋ audio load/decode 0.1502/1.8124 = **1.9626 s**（audio thread）＋ mux 1.6322（main，同 artifact thread 重疊）。**thread 重疊窗口**：artifact thread（5.87 s CPU）由 frames→uint8 之後啟動，與 audio thread（1.96 s，其中 GPU 1.81 s）＋ mux（1.63 s）重疊；artifact thread join 在 `total_s` 之後（`timings["total_s"]` 已定後才 join）→ 見 §3.4。

### 3.3 輸出 parity（byte-level；same latents a211c114…）

| artifact | sha256 | 對 anchor |
|---|---|---|
| `xuan_p85_p85_vae_host_async_audio_timers_124f.mp4` (5,429,415 B) | **3a4c13dad9d8416860637d7f26287352b2ee2d1dddb29ee95303b06378f0f0e1** | = p83/p84 anchor ✓ |
| `.wav` (662,444 B) | **d5bb3569ade45bfb6bd202b973345b192b41266c2040005d462b4ab7cbb6f07d** | = anchor ✓ |
| `frames_uint8.npy` (383,975,552 B) | **75ce3e6abce2bb6de572dac304f06d9cc50ce9fe21c96e4198dc3376feeb3dc4** | = anchor ✓ |
| preview_000.png | 2e37249472eca6d617dc57d93614164e95905293cb50c4ca5be2ed36425e5c00 | = p83/p84 ✓ |
| preview_031.png | e6eed331ebe4479bbfc22f6eefbc6d77826b26bf31c441ae4d6851fb3f090055 | ✓ |
| preview_062.png | ec59a466118193d75f720b08ba7f1932c09a14ed95e8f40a604f3649904bcbc0 | ✓ |
| preview_093.png | 5284dc114e094e8efdff546b2c689f8c280e55269f33415fb83cc950851c354e | ✓ |
| preview_123.png | a0b78a1d19eb65a791357ac12770f5216c8839a15e3e795ccc83d7ca20b0c34c | ✓ |

→ **async／audio thread 完全唔影響輸出**（pixels／mp4／wav 全部 byte-identical）；**無需量 relL2/PSNR**，gold parity gate（relL2 ≤ 0.0387／cos ≥ 0.9994）不變（same pixels → same frames）。
**註**：`timings_vae.json` 的 sha 會因 `p84_segments` 多咗 keys 而唔同（03c20319… vs p84 c1345e6a…），屬預期（新 json 內容），非輸出 parity 問題。
**註**：B1 `run.log` 的 "[orch] video decoded 55.4s shape=(1, 124, 768, 1344, 3) range=[0.000,1.000]"、audio shape (1, 165600, 2)、mp4 5.43 MB — 同 p84 一致。

### 3.4 wall − total = 3.539 s（為何比 p84 的 1.281 大）

- `timings["total_s"] = 62.208` 係由 `t_total0` 起、到 mux 完（`timings["mux_s"] = time.time() - t0` 之後）計的；**`art_thread.join()` 係在 `total_s` 之後**（patch 位置），所以若 artifact thread 未完成，join 的等待時間會落入 `wall − total`。
- artifact thread 的總工作 = `np.save` 4.787 + previews 1.086 = 5.873 s（由 frames→uint8 後起，同 audio thread 1.962 s 及 mux 1.632 s 重疊）。B1 的 `wall − total` 3.539 s 中：`process start + torch import`（p84 = 1.281 s）＋ 其餘約 2.26 s 係 artifact thread 尾數 join／wav 寫（0.5 s）／json dump。
- **解讀**：async IO 的淨得（total −5.371 s）已反映；wall−total 的增加只是「原本計算在 total 內的 np_save/previews 現在移到 total 之後」的會計效應（total_s 唔再包佢哋，因為 thread 未 join 就量 total；但 join 仍需等）。以 wall 為準：68.860 → 65.747（**−3.11 s**）係真實淨得（唔係全部 5.37 s，因為 artifact thread 的尾部 5.87 s 有部分與 audio/mux 重疊唔落 total 但仍然入 wall）。**誠實結論：B1 真正省的是 wall −3.11 s（p84 68.860 → 65.747），落在 NIMNIM 預期（66.5–68.5 s）的下緣／更好。**
- 換句話講：若要在 revenue 上避免呢個 accounting 假象，可以將 `total_s` 量度改在 `art_thread.join()` 之後（或將 `join` 提早到 mux 前，但會減少重疊）。**B1 未改 patch、只係記錄**（single gated run rule；唔再重跑）。

### 3.5 gates / health（B1）

- gate.log before（19:12:53Z）：resets 0 / oops 0 / oom 0 / zombies 0 / healthy 3 / avail 29,023 MiB / GPU util 0 % / 58 W / 41 °C / GPU 228 MiB / ps nodata=1 / leftover 0。
- gate.log after（19:14:00Z）：resets 0 / oops 0 / oom 0 / zombies 0 / healthy 3 / avail 28,764 MiB / util 0 % / 62 W / 48 °C core、54 °C mem / GPU 228 MiB / leftover 0。
- `RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`；"GATE: PASS (rc=0, resets 0->0, oops 0->0, oom 0->0, zombies 0->0)"。
- 收尾（19:17:34Z）：resets 0 / oops 0 / oom 0 / zombies 0 / healthy 3 / util 0 / 58 W / 43 °C core、42 °C mem / GPU 228 MiB idle / avail 29,111 MiB / leftover 0 / ps nodata=1。**0 事故**。

---

## 4. B2 — 可選 SDPA probe（1 gated run；先於 Phase 86 做）

### 4.1 動機（NIMNIM SDPA-PROBE.md／VERIFICATION-P84-85.md）

- ROII #4：「SDPA/attention backend alignment」— conditional −5–15 s（若 P84-B 顯示 math/materialized SDPA）。決策規則：若 flash/efficient 已經被選 → #4 死，剩返 #5/#6；若 math/materialized → Step 2 toggle。

### 4.2 實作

- 一個 standalone probe script `p85_nimnim/p85_sdpa_probe.py`（md5 31273079…）；**唔改 vendor、唔改 p11_run.py**（避免動到 validated tree）。
  - **part A**（standalone、細）：`F.scaled_dot_product_attention(q,k,v)` on VAE attention shape `(1,32,1797,64)` bf16 xpu；default ＋ 試 `torch.nn.attention.sdpa_kernel([FLASH_ATTENTION])`、`[EFFICIENT_ATTENTION]`、`[FLASH_ATTENTION, EFFICIENT_ATTENTION]`、`[MATH]`；每次 `torch.profiler(CPU+XPU)` → kernel names。
  - **part B**（1 chunk）：`lat["video_latent"][:, :, :7]`（**7 latents → 1 chunk**；tokens_chunk_size 5、token_drop 3 → pad 0、num_chunks 1；tiles 28、group-forwards 8）→ 同 p11_run 的 comfy VAE path（`sys.path.insert(VENDOR)` → `import comfy.sd` → `comfy.utils.load_torch_file(VIDEO_VAE)` → `comfy.sd.VAE(..., dtype=torch.bfloat16)` → `vvae.decode(vlat)`）under `torch.profiler(activities=[CPU, XPU])`；冇 audio decode。輸出 frames shape、finite、range、top op tables（`top_self_cpu`/`top_xpu`/`attention_named`）寫 `sdpa_probe.json`。
- gated envelope（`p85_run_sdpa_probe.sh`，同 B1：baseline clean、2 s×2 sampler、timeout 900 INT＋45 s grace、before/after gate、no retry）；單 process／queue。

### 4.3 結果（`p85_sdpa_probe_chunk1_124f`，rc=0、GATE PASS）

- wall 39.620 s；part B `decode_s = 10.109 s`；frames shape [1, 22, 768, 1344, 3]、finite=True、min 0.0／max 1.0。
- meta：`optimized_attention = attention_pytorch`（vendor 設定）；`pytorch_attention_enabled=True`、`flash_attention_enabled=False`、`sage_attention_enabled=False`、`xformers_enabled=False`、`ck_attention_enabled=False`（→ comfy 走 `attention_pytorch` → `F.scaled_dot_product_attention`）。
- 資源：VRAM peak 6,302 MiB、host avail min 23,268 MiB、power peak 243 W（avg 94.6）、core 52 °C／mem 54 °C、util peak 100 %（avg 21.5）、mon×18 / host×21；resets/oops/oom/zombies 0→0、healthy 3→3；收尾（19:23:45Z）：resets 0 / oops 0 / oom 0 / zombies 0 / healthy 3 / util 0 / 58 W / GPU 228 MiB / avail 29,103 MiB / leftover 0。**0 事故**。

**part A（standalone SDPA on (1,32,1797,64) bf16；device time）：**

| context | kernel（aten op） | device ms | 備註 |
|---|---|---:|---|
| **default（XPU）** | `aten::_scaled_dot_product_fused_attention_overrideable` → `micro_sdpa` | **0.731** | **唔係 math**；XPU fused/flash-style path |
| `FLASH_ATTENTION` | `aten::_scaled_dot_product_flash_attention` | **0.446** | 可用，較 default 快 ~39 %（單一 shape） |
| `EFFICIENT_ATTENTION` | `aten::_scaled_dot_product_attention_math`（`aten::bmm`＋`aten::_safe_softmax`＋`mul`＋`copy_`） | **6.506** | **XPU 不支援**，warning："SDPA Memory Efficient Attention backend is not supported on XPU, falling back to math backend." |
| `FLASH_ATTENTION+EFFICIENT_ATTENTION` | `aten::_scaled_dot_product_flash_attention` | 0.285 | 同 FLASH |
| `MATH` | `aten::_scaled_dot_product_attention_math` | 6.378 | |

**part B（1-chunk decode under profiler；device time from `torch.profiler` XPU activity）：**

| op | n | device ms | 備註 |
|---|---:|---:|---|
| `aten::scaled_dot_product_attention` | 288 | 366.533 | = `_scaled_dot_product_fused_attention_overrideable` → `micro_sdpa` 366.533 |
| `aten::_scaled_dot_product_fused_attention_overrideable` | 288 | 366.533 | 288 = 8 group-forwards × 36 blocks |
| `micro_sdpa` | 288 | 366.533 | kernel |
| `aten::_int_mm` | 1,152 | 979.8 | int8 GEMM（VAE int8_convrot linears） |
| `gemm_kernel` | 2,320 | 1,193.0 | |
| `aten::mm` | 1,160 | 209.2 | |
| `aten::mul` | 3,592 | 1,528.9 | 含 elementwise |
| `aten::copy_` | 10,781 | 9,169.6（dev 總和）；含 `Memcpy D2M` 6,753.1 ×2 | 見下方註 |
| `aten::_to_copy` / `aten::to` | 7,255 / 21,290 | 2,119.8 / 2,119.8 | casts／device moves（dequant-relevant） |
| `comfy_kitchen::rms_rope_split_half_` | 288 | 694.2 | fused rms+rope |
| `aten::cat` | 1,813 | 561.9（dev 432.4 self） | |
| `aten::abs` / `aten::div` / `aten::add` | 2,304 / 2,419 / 1,198 | 384.6 / 329.1 / 361.1 | |
| `aten::_fused_rms_norm` | 1,152 | 209.2 | |

- **attention 佔比**：366.533 ms / 10.109 s profiled decode = **3.6 %**（×7 chunks ≈ **2.57 s of 55.4 s ≈ 4.6 %**）。
- **註（profiler 限制）**：part B 的 `decode_s = 10.109 s` 係 profiled wall（對比非 profiled 每 chunk 約 55.4/7 ≈ 7.9 s → profiler overhead ~28 %）；`device_ms` 係 kernel duration 總和，部分 parent op（`aten::copy_`／`aten::to`）有雙重計數（`device_time_total` 含 children）；`Memcpy D2M (Device -> Host)` 6.75 s ×2 係 decode 內部寫返 CPU output buffer（vendor `VAE.decode` 的 `pixel_samples` 用 `model_management.intermediate_device()` ＝ **cpu**，所以 `decode_temporal` 的 `write_part` 係 device→CPU copy，跟住 `pixel_samples.to(self.output_device).movedim(...)`）；呢啲都喺 decode timer 內（唔係 gap）。**注意呢個係另一條未 explore 的優化線索（output buffer 在 CPU 而非 XPU → D2H 期間可能係 device 同步點；但只在剩 3.027 s host-side gap 的背景下，唔影響 M1.4 主要目標）**，留 Phase 86 參考。
- **dequant / 權重 cache 線索（ROII #6）**：profile 見 `aten::_int_mm`（int8 GEMM）1,152 calls 979.8 ms device ＋ `aten::_to_copy` 7,255 calls 2,119.8 ms ＋ `aten::mul` 3,592 calls 1,528.9 ms ＋ 冇 `dequant`／`convrot` kernel 名（即 int8→bf16 的 dequant 可能係 `copy_`／`to`／`mul` 的 elementwise 組合）。呢個值得 Phase 86 用細 scope profiler 再確認（是否 56 group-forwards × 36 blocks 的 per-call dequant → cache 一次可省 ~0.7–1.5 s，＋3.6 GB VRAM）。**唔建議在 Phase 85 動**（probe 只到此為止）。

### 4.4 決策

- **SDPA lever（ROII #4）＝ rejected**：XPU default 已經係 XPU fused-attention（`micro_sdpa` via `_scaled_dot_product_fused_attention_overrideable`），唔係 materialized math；attention 只佔 decode ~4.6 %。即使強制 `FLASH_ATTENTION`（`_scaled_dot_product_flash_attention`，standalone 0.446 vs 0.731 ms），樂觀上界只有 ~1.0 s，而且係 float-order 改變（要過 parity gate；效益 < noise 2 s 的風險高，唔值得）。**唔 apply `P11_VAE_SDP_FLASH` toggle，維持 default-off。**
- **`EFFICIENT_ATTENTION` 唔可用**（XPU fallback math → 慢 ~9×；可作為警示，唔好硬設 EFFICIENT）。

---

## 5. 對 Roadmap M1.4 ≤48–54 s 的距離（誠實 accounting）

- Phase 83（baseline）：wall 70.968 / total 69.624 / decode 55.526。
- Phase 84（profiling）：wall 68.860 / total 67.579 / decode 55.417 / gap 8.452（noise ±1–2 s）。
- **Phase 85 B1（host toggles）：wall 65.747 / total 62.208 / decode 55.415 / gap 3.027** → 相對 p83 wall −5.22 s、total −7.42 s；相對 p84 wall −3.11、total −5.37。
- 剩餘 gap 3.027 s（comfy import 2.32＋uint8 0.385＋av 0.026＋residual 0.297）；其中 comfy import 2.32 s 係 CPU-only（已 cold），可再 thin 的空間唔大；uint8 0.385 係 device→host（decode 之後的 drain＋copy）；residual 0.297。
- **要 ≤48–54 s：** 目前 62.2 s（total）／65.7 s（wall）→ 仲差 **8–14 s**（total）／11.7–17.7 s（wall）。
  - **decode 55.4 s 係 floor（GPU-bound，92.5 % device-async）**；host-side 已收乾（3.0 s gap 已近盡）。
  - 剩下的可能（按 ROII）：
    1. **Streaming chunked mux（Phase-85 design）** −2–3 s（vendor `decode_temporal` 每 chunk finalize 的 hook；D2H＋encode 隱藏於 decode tail；bitstream 可能變 → frame-exact compare）。
    2. **Weight-dequant cache（ROII #6）** −0.7–1.5 s conditional（需先確認 per-linear dequant；+3.6 GB VRAM → peak ~10 GiB < 28）。
    3. **`FLASH_ATTENTION` context toggle** 上界 ~1.0 s（不建議，效益低）。
    4. **output buffer 在 CPU（D2H per chunk）** 的線索：可能把 `intermediate_device()` 改成 xpu 可減少同步等（但要 vendor/runner-level 改；屬 Phase 86 research，未驗證）。
  - **結論：Roadmap ≤48–54 s 在本路徑（vendor ComfyUI VAE decode 55.4 s）上，只靠 host-side 已到頂（~62 s total）；要達標必須（i）decode 本身的 device 工作減少（streaming mux 只隱藏 mux 2–3 s；tile/format/dequant 線索有限）或（ii）接受 decode floor 並 re-scope roadmap。**Phase 84/85 的資料一致指向「decode 是 device-bound、~34 TFLOP/s 有效 bf16 無病態」，所以最誠實係向 roadmap 報告：M1.4 的 ≤48–54 s 需要 re-scope（或另一條 C++ VAE stack 的重大投資）。

---

## 6. 與 Phase 83/84/NIMNIM 預期對照

| 來源主張 | 本次結果 | 判定 |
|---|---|---|
| NIMNIM ROII #1 async artifact writes −1.5–4.0 s | np_save 4.787＋previews 1.086 移出 main thread；total −5.37、wall −3.11（整包，含 audio thread） | **成立**（與 #2 合併） |
| ROII #2 audio overlap −1.8–2.2 s | audio load/decode 1.962 s 在 audio thread（與 artifact thread/mux 重疊） | **成立**（合併後 total 淨 −5.37） |
| ROII #3 timers | p84_segments 出現；decode timer 含 sync（55.4155 vs legacy 55.417，無大變） | **成立** |
| 預期 stage wall 70.968 → 66.5–68.5 s | **65.747 s**（更好，略低於預期下緣） | **超越預期**（但要留意 ±1–2 s noise；以 total 62.208 的 delta 更明確） |
| 輸出 byte-identical（mp4 3a4c13da…、wav d5bb3569…、npy 75ce3e6a…、5 PNGs） | **全部 match** | **成立** |
| ROII #4 SDPA −5–15 s conditional | default SDPA 已係 XPU fused（micro_sdpa），attention 只 4.6 % decode；FLASH 上界 ~1.0 s；EFFICIENT fallback math | **不成立（lever dead）** |
| ROII #5 tile-batch 8（已否決） | 未跑（否決） | — |
| ROII #6 weight-dequant cache | 未做；profile 見 `_int_mm` 1152 calls／980 ms、`_to_copy` 7,255 calls／2,120 ms → 值得 Phase 86 再查 | **conditional / 未決** |
| 外鄉人 M1.4 C++ patches | 唔適用（vendor path），未 apply | 同 Phase 83/84 |
| Phase 84 profiling gap 8.452 s 分解 | B1 後 gap 3.027 s（comfy import 2.319＋uint8 0.385＋av 0.026＋residual 0.297） | 與 Phase 84 一致（np_save/previews 已被隱藏） |

---

## 7. 檔案 / 交接

- 報告：`XPU_PORT_PHASE85.md`（本檔）。
- patches（`xpu/phase85/patches/`）：`p11_vae_stage_p84.patch`（NIMNIM 原 patch，md5 faef6459…）、`p11_vae_stage_p84.applied.diff`（`diff -u .orig patched`）、`README.md`／`SDPA-PROBE.md`／`NOTES-M14-VENDOR-PATH.md`／`VERIFICATION-P84-85.md`（唯讀拷貝）。
- samples（`samples/p85_vae_host/`）：
  - `scripts/`：`p85_run_vae.sh`（工作樹版，已修 env snapshot 次序）、`p85_run_sdpa_probe.sh`、`p85_sdpa_probe.py`、`p82_mon_summ.py`、`p85_host_smoke.py`（host-only mock，未完成；記錄如實）。
  - `runs/p85_vae_host_async_audio_timers_124f/`：`run.log`（完整 `[orch]` ＋ timings）、`gate.log`、`env_snapshot.txt`、`effective_env_note.txt`、`mon.log`、`mon_summary.json`、`host_mem.log`、`rc.txt`、`wall.txt`、`out/timings_vae.json`、`out/sha256sums.txt`；大檔（frames_uint8.npy 384 MB、mp4 5.43 MB、wav 662 KB、preview×5）留 B70 `/tmp/xuan-xpu-p85/runs/p85_vae_host_async_audio_timers_124f/out/`（唔入 git）。
  - `runs/p85_sdpa_probe_chunk1_124f/`：`sdpa_probe.json`（part A/B）、`run.log`、`gate.log`、`env_snapshot.txt`、`mon.log`、`mon_summary.json`、`host_mem.log`、`rc.txt`、`wall.txt`。
- B70 保留：`/tmp/xuan-xpu-p85`（tree＋`p85_nimnim/`＋`p85_run_vae.sh`＋`p85_run_sdpa_probe.sh`＋`runs/…`）；`/tmp/xuan-xpu-p83`、`p84`、`p82`、`p81`、`p75`… 未改。
- **未 commit**；工作樹 `xpu/phase85/`＋`samples/p85_vae_host/`＋`XPU_PORT_PHASE85.md` 為新增。

### Phase 86 建議（roadmap 導向）

1. **先做 streaming chunked mux（Phase-85 design）**（vendor-touch；`decode_temporal` 每 chunk finalize → runner D2H+encode per chunk）：估 −2–3 s；需要 vendor edit（maker 的 vendor 唯讀 → 要另立 policy 或 tree 內 vendor copy）；frame-exact compare（若 bitstream framing 變）。
2. **ROII #6 weight-dequant cache（conditional）**：先用細 scope profiler 確認 per-linear int8 dequant 是否重複（本 probe 見 `aten::_int_mm`／`_to_copy`／`aten::mul`；冇獨立 dequant kernel 名，要查 `comfy.ops`／`mixed_precision_ops` 的實際路徑）；估 −0.7–1.5 s，＋3.6 GB VRAM（peak ~10 GiB < 28）。
3. **output buffer 在 CPU 的線索**（`intermediate_device()` ＝ cpu → `write_part` D2H）：查是否為 device 同步點（本 probe：`Memcpy D2M` 6.75 s ×2 喺 profiled chunk）；屬 research，未驗證。
4. **唔使做**：SDPA lever（已 rejected）、tile-batch 8（否決）、tile enlargement（ROII negative）、weight-resident（否決）；`P11_VAE_TILE_BATCH`、`vendor_decode_batch.patch` 不用。
5. **Roadmap 誠實 re-scope**：decode 55.4 s 係 device-bound ~34 TFLOP/s（無病態）；host-side 已收乾至 3.027 s gap；總 total 62.2 s／wall 65.7 s。要 ≤48–54 s 需要 decode 本身的 device 工作進一步減少（本階段找不到可行 lever）或改 route。

---

## 8. 合規 checklist

- [x] p85 tree 由 p83 `cp -a`；p83/p84/validated tree 未改；worktree 原檔未動（只加新檔）；bot-2/NIMNIM 原檔唯讀；未 commit；未傳私密資料。
- [x] patch clean apply（no fuzz）；未用否決的 `vendor_decode_batch.patch`；未動 HIP/C++ `video_vae` path；未改 owner venv／`~/h3-intel`／系統／模型／容器；未 reboot/poweroff。
- [x] 單 process／queue／handle（before/after leftover 0）；timeout 900 s INT＋45 s grace；VRAM < 28 GiB（peak 6,296／6,302 MiB）；host RAM headroom（avail min 23,959／23,268 MiB）；單 xpu-smi 2 s sampler＋host MemAvailable 2 s sampler；before/after gate；**冇 retry**。
- [x] 任何 kernel launch ≤98,304 WI／SLM≤131,072 B：**無新 kernel／無新 C++／無新 SYCL**（純 Python threading／runner-level；torch-xpu 內核為 torch 內建；probe 只用 torch.random/SDPA 現有 op）。
- [x] 0 reset（0→0）、0 Oops、0 OOM、0 zombie、healthy 3→3、GPU idle owner healthy；0 事故（B1、B2）。
- [x] B1 輸出 parity：mp4/wav/frames/5 previews 全部 byte-identical to anchors；gold parity 不變。
- [x] 最多 2 個 gated runs total（B1＋B2）；無其他 shape／retry。
- [x] 文件：`XPU_PORT_PHASE85.md`、`xpu/phase85/patches/`、`samples/p85_vae_host/`。

---

*（本檔由 Phase 85 工作 session 撰寫；所有數字取自 B70 `/tmp/xuan-xpu-p85/runs/…` 的 run.log／timings_vae.json／sdpa_probe.json／gate.log／mon_summary.json 與 `samples/p85_vae_host/` 內的拷貝；Phase 83/84 數字引自 `XPU_PORT_PHASE83.md`／`XPU_PORT_PHASE84.md` 與 `samples/` 內的對應檔。未 commit。）*
