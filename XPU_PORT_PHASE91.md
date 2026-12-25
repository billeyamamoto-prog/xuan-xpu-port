# XPU 第九十一階段：M3.1 Spectral Tracing — reconcile 到 p90 tree、靜態/host 測試、一次 gated `P11_SPECTRAL=on` DiT 8-step run（品質 gate FAIL）＋ CPU-only 診斷（item 410）

日期：2026-12-26（CST 06:07–06:53；UTC 22:07–22:53）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p91`（由 `/tmp/xuan-xpu-p90` tar copy；**保留**）；`/tmp/xuan-xpu-p90`（validated）、`p89`、`p88`、`p82`、`p75` 原樣保留未改 · bot-2／NIMNIM 原檔唯讀（`SPECTRAL_M31.md`、`patches/p11_spectral_p11run.patch`、`tests/test_spectral_host_py.py` 只讀；test 只 copy） · 未改 owner venv／`~/h3-intel`（vendor 唯讀）／系統套件／模型／容器 · 未 reboot/poweroff · **冇 build、冇改 C++、冇新 kernel**（lib 仍 7451dda5…）· 所有 GPU 動作 = 一次 gated DiT run；probe 全部 host-tensor CPU-side（owner 批准）。
環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1、oneDNN 2026.1.1、owner venv torch 2.15.0+xpu、xpu-smi 2.2.0、uptime 17:14→17:59（連續、冇 reboot）。**pre-run baseline（06:08 CST / 22:08Z）：resets=0 / Oops=0 / OOM=0 / zombies=0 / healthy=3 / GPU idle 228 MiB / 58 W / 41/42 °C / host avail 29,376 MiB / leftover p11_run=0。**

> **本階段一句話**：把 NIMNIM M3.1 spectral sketch（`P11_SPECTRAL=off|on|speed`）reconcile 到 **p90 tree**（base runner a0e85412…、lib 7451dda5…）的 p91 copy（runner md5 **4f4c518a…**，5 removed／116 added；p89 VAE default-ON toggles、streaming、P87.1 binding、p82 micro default 全部保留；**off default = inert**）→ guard PASS（md5／AST／py_compile／NIMNIM host mirror **13/13**／p89 checks／CPU self-test）。**一次** gated 8-step `--stage dit` `P11_SPECTRAL=on` run（`spectral_on_124f`）：**GATE PASS、rc=0、resets 0→0、Oops／OOM／zombie 0、healthy 3、0 fallback**；**DiT wall 182.264 s**（vs p90 218.970 s，**−36.71 s／−16.8 %**；load 11.98／refiner 0.73／sampler 168.53），spectral steps forward **7,672／7,491 ms**（attn 3,847／3,863、kv 1,654／1,530、mlp 1,535／1,492；模型預期 7.4–8.3 s ✓ 命中）；**VRAM peak 25,150 MiB**（<28 GiB）、host avail min 27,664 MiB、power 399 W、68/74 °C。**但品質 gate FAIL**：latents vs p90 anchor a211c114…：video **relL2 1.1118**（cos 0.3099、maxabs 5.85），**audio 不是 bit-identical**（relL2 0.694、cos 0.768）——儘管 audio 路徑程式未改（host self-test 證明 audio velocity bit-equal）；fail-closed fallback 冇觸發。依 task 規則「gate fail → 停手、不 retry、不跑 speed」：**Run 2 `speed` 冇跑**，GPU 動作在此停止。**owner 批准後**做 CPU-side host-tensor probe（單 process、VRAM idle 228 MiB、resets 0、Oops 0、healthy 3）：`p10_reset(S') → forward → p10_reset(S) → forward` 與 clean full-S **bit-exact**（A1=A1b=A3、D1=D4）；S'=17020 的 upload/forward finite（B/D）；low-layout 嘅 **audio RoPE rows 與 full layout 唔同**（audio 位置由 video frame grid 嘅 w_grid 決定）；spectral step 嘅 float32 cast／audio detach 在 mock-lib CPU self-test 下 audio 全部 bit-equal（C）。→**「reset/卡數／state／table 傳輸／I/O bookkeeping」全部排除**；root cause **唔係** p10_reset 損壞或 table 錯，而最可能係**演算法本身**（前 2 步喺 OOD 嘅 2/3 grid 做 velocity 造成 trajectory 分歧——NIMNIM SPECTRAL_M31.md §1f 已標明「relL2 唔會細、唔應用作 gate」；audio 經 shared attention 被捲入），但 **probe 未能直接定位**（本階段不再跑 GPU run；Phase 92 需先做決定性診斷）。**報告＋patches＋samples 已寫；未 commit。**

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 410，Roadmap M3.1）** | (1) reconcile spectral patch 到 p90 tree copy（不改 validated tree／worktree／bot-2／NIMNIM 原檔、不 commit）；靜態／host 測試；(2) **最多 2 個 long runs**：Run 1 `P11_SPECTRAL=on` gated 8-step DiT full cell（default micro1、env `P11_SPECTRAL=on`、timeout 1200 s INT＋45 s grace、單 process／queue／handle、VRAM<28 GiB、host RAM、monitor、no retry）；gate fail → 停手、不 retry、不跑 speed；Run 2 `speed` 只在 Run 1 pass；(3) 文件／交接（Phase 92：VAE decode／perceptual、default／owner 決定、M3.2 cache、M2／M4）。 |
| **p91 tree（B70 `/tmp/xuan-xpu-p91`，保留）** | `/tmp/xuan-xpu-p90` tar copy（排除 `__pycache__`；1.6 GB）。`work/xpu/phase11/p11_run.py` md5 **4f4c518a8a64099c71d900882eecd1a6**（reconciled spectral；`.p90.orig` **a0e85412…** 保留、`.p88.orig` a9289b8c…、`.p87.1.orig`、`.p87.orig`、`.p85.orig` 帶入）；`build/libp10dit.so` **7451dda5…**（＝p82/p90，**冇 rebuild**）；vendor snapshot `vae.py` **b30098d1…**（owner 46834758… 未改）；`runs/p82_default_res8/out/final_latents.pt` sha256 **a211c114…**；TE cache `te_124f/` 502e5330…／660ec6bb…／eba60a88…；`p91_run_spectral.sh`、`p91_guard.sh`、`p91_selftest_runner.py`、`p91_probe_{a..e}.py`、`p91_cpu_so_reset_probe.py`、`p91_latent_cmp.py`、`p91_latent_from_logs.py`、`p91_spectral_reconciled_p11run.diff`、`test_spectral_host_py.py`。**冇 build、冇改 C++、冇改 p90/p89/p82 tree、冇 commit。** |
| ** reconcile／merge（唯一改動）** | NIMNIM `patches/p11_spectral_p11run.patch` sketch（base 5e63083b＝p74/75 copy）`git apply -p1` 可 cleanly 套到 5e63083b；但 **p90 tree runner 係 a0e85412…**（＝5e63083b ＋ p87.1 一行 ＋ p89 VAE toggles default-ON ＋ P87_VENDOR 等；diff 相對 5e63083b 只在 imports、VENDOR 行、vae toggle block，**唔掂 spectral hunks 嘅內容**）。所以把 sketch 嘅 spectral 改動 **逐 hunk 重新 anchor** 到 a0e85412（唔整檔覆蓋）：`--spectral` 選項、`P11_SPECTRAL` default off、2b state builder（reduced `PackedLayout` → 自己嘅 cos/sin／segments／S'）、`mod_segments_for(sigma_v, lay=None)`（layout→lay refactor，default＝full layout）、`model_step_spectral()`（downsample→reduced embed/upload/forward→unpatchify→out-of-place bilinear upsample→同 scheduler 輸入；`except → model_step()` fail-closed）、`model_step_auto()` ＋ `cur_reset` tracker（reset 到 S'、返 S）、2 個 dispatch 位。**diff：5 removed／116 added**（`p91_spectral_reconciled_p11run.diff` md5 4922e9b2…；`git apply --check` 到 `.p90.orig` copy → md5 = 4f4c518a…）。p89 VAE toggle block **byte-identical**；P87.1 binding、fail-closed literals、VAE streaming、`--stage all/dit/vae`、p82 micro default（runner 不讀 `P11_ATTN_MICRO`）全部保留。 |
| **靜態／host 測試（CPU only，冇 GPU kernel）** | `p91_guard.sh` → **GUARD: PASS**（`p91_guard.out`）：md5 identity ×15（p90/p89 runner a0e85412 未改、p90/p89/p82 lib 7451dda5 未改、p91 runner 4f4c518a、`.p90.orig`、vendor、owner vendor 未改、anchor、TE hashes、diff md5、git apply round-trip）；AST／py_compile（owner venv）；p89 default-ON literals、P87.1 binding order、fail-closed literals；spectral literals（default off／`--spectral` choices／model_step×3／2 dispatch／fail-closed／2 bilinear sites）；runner script 靜態（`unset P11_SPECTRAL`＋`export P11_SPECTRAL=$SPEC`、`P10_VSCALE` 2^-12、`timeout -k 45 --signal=INT`、一個 DiT invocation、冇 `--stage all`、gate fail on fallback line、補 spectral mode line）。**NIMNIM `test_spectral_host_py.py`（原檔未改；copy 至 p91 tree）13/13 PASS**（t1a–t3e）。`p89_static_runner_check.py`：p89 語意／binding／fail-closed／vendor hook 全 PASS（**2 個 diff-vs-p88 scope checks 必然 FAIL**，因 p91 runner 在 p89 上加咗 spectral）。`p91_selftest_runner.py` → **PASS**（mock P10Lib、torch CPU、零 XPU tensor；synthetic cell 6×12）：off＝inert（1 reset、full S、無 spectral print）；on＝steps 0–1 S'、step 2 返 S（無 fallback line）；speed＝steps 0–2；fail-closed fallback 有 print＋full-res forward；**audio velocity 每步 bit-equal 全量 model_step、audio latents bit-equal**；real-cell grid 32×56→S'=17020、24×42→S'=9768。 |
| **Run 1（唯一 gated GPU run）`spectral_on_124f`** | `bash ./p91_run_spectral.sh spectral_on_124f 1200 8 res_multistep on`：export `PYTHONUNBUFFERED=1 P87_VENDOR=…/vendor_snapshot/ComfyUI P10_VSCALE=0.000244140625 P11_SPECTRAL=on`；unset `P11_ATTN_MICRO` 等（lib default micro1）；`--stage dit --te-dir te_124f --frames 124 --width 1344 --height 768 --steps 8 --sampler res_multistep --seed 4242 --nlayers 50 --chunk 0 --dit-lib …/libp10dit.so --name xuan_p91_spectral_on_124f`。**rc=0、GATE PASS（resets 0→0、oops 0→0、oom 0→0、zombies 0→0）、healthy 3→3**；log 有 `[orch] spectral mode=on: steps 0-1 S'=17020 grid 32x56`、`finite=True/True` 每步、`stopping after latents`；**冇** `spectral step failed`、冇 traceback／Error／FAILED。 |
| **Timing（Run 1 vs p90 DiT）** | **DiT wall 182.264 s**（p90 218.970 → **−36.71 s／−16.8 %**）；`[orch] DiT part: 181.3s (load 12.0s, text_refiner 0.73s, sampler 168.5s)`；dit_load **11.981**（p90 13.345）、text_refiner **0.731**（0.722）、sampler **168.530**（203.878）、p10_reset 0.022、p10_mem [18,470.8, 2,808.2, 21,279.1]（full S；step 2 後，ws 與 p90 同）。**forward ms [7,672.3, 7,490.8, 25,132.9, 25,095.4, 25,132.4, 25,141.1, 25,154.5, 25,156.2]**（step 0–1 spectral；step 2–7 full-res 平均 25,135.4≈p90 25,120）。**attn [3,846.9, 3,863.1, 16,873.4, …, 16,953.9]**（spectral 平均 3,855.0 vs full 16,930.3 → ×0.228）、**kv [1,654.1, 1,529.7, 3,406.9, …]**（1,591.9）、**mlp [1,535.1, 1,491.9, 3,432.7, …]**（1,513.5）、final [38.5, 33.9, 84.3, …]、embed [83.0, 79.7, 181.5, …]、upload [41.1, 14.5, 94.7, 31.4, …]。spectral 每步節省 ≈17.5 s／17.6 s（模型預期 7.4–8.3 s/step ✓）；8-step forward 合計 165.98 s（p90 200.96）。 |
| **品質 gate（FAIL）** | `p91_latent_cmp.py`（CPU，runs/p82_default_res8 anchor a211c114… vs spectral run sha256 **f3827ab5…**）：**video_latent relL2 1.1118、cos 0.3099、maxabs 5.853、meanabs 1.008、anchor_rms 1.1463→run_rms 1.0159、norm 2168.78→1922.09**；**audio_latent relL2 0.6942、cos 0.7676、maxabs 1.546、meanabs 0.277、anchor_rms 0.5106→run_rms 0.5282、bit_equal false**；finite=true／true。gate：`gate_video_relL2=FAIL`（門檻 2e-2）、`gate_audio_bit_identical=NOTE:not bit-identical`、`gate_finite=PASS`。per-latent-t relL2 全部 1.08–1.18（唔係局部問題）。**fail-closed fallback 冇觸發**（log 無 `spectral step failed`）。`rms_from_logs`：x_v rms 步序 [1.0041, 1.0089, 0.9691, …, 1.0159] vs anchor [0.9887, 0.9734, 0.9535, …, 1.1463]（ratio 1.006–1.037 → step 7 0.886）；x_a rms numeral 極貼 anchor（[0.9765, 0.9627, …, 2.1127] vs [0.9756, 0.9627, …, 2.0424]）。 |
| **資源／健康（Run 1）** | monitor（2 s xpu-smi 81 samples＋host 92 samples）：**VRAM peak 25,150 MiB**（top3 24,791／24,977／25,150；avg 22,677.3）→ **<28 GiB ✓（餘 ~2.9 GiB）**、≤25.0 GiB ✓（25,150 MiB＝24.56 GiB）；**host avail min 27,664 MiB**（max 29,273）；**power peak 399 W**（avg 339.8）；**core 68 °C／mem 74 °C**；util peak 100 %（avg 93.1 %）。baseline（22:21:28Z）：resets 0／oops 0／oom 0／zombies 0／healthy 3／avail 29,288／util 0／58 W／41/42 °C／228 MiB／nodata 1／leftover 0 → after_dit（22:24:31Z）：0/0/0/0／healthy 3／avail 29,193／util 0／82 W／58/70 °C／415 MiB／leftover 0 → `RESET 0→0 OOPS 0→0 OOM 0→0 ZOMBIES 0→0`。**收尾（22:53:26Z）：resets 0／oops 0／oom 0／zombies 0／healthy 3／util 0／59 W／43/48 °C／GPU idle 228 MiB／avail 29,063 MiB／nodata 1／leftover 0／uptime 17:59。** **0 事故、0 retry、1 GPU run**。 |
| **Run 2 `speed`** | **冇跑**（Run 1 品質 gate FAIL → 依 task 規則停手、不 retry、不跑 speed）。 |
| **CPU-side 診斷（owner 批准；host tensors、單 process、冇 torch.xpu tensor；VRAM idle 228 MiB、resets 0、healthy 3）** | **A**（`p91_probe_a.py`，P10_VSCALE 2^-12，valid `mod_segments_for` rows）：A1 clean full-S forward → A1b 再次 → **A1==A1b bit-exact**（video＋audio relL2 0.0）；A2 `S'=17020`（reset 12.1 ms；ws 2,019.7 MiB；embed 16,576 rows；forward 7.6 s；finite）；A3 back to full-S → **A1 vs A3 bit-exact（video＋audio）**。→ **p10_reset(S') 與 switch-back 唔會損壞 state／卡數**。**D**（`p91_probe_d.py`）：D1 full-S vs D4 full-S after round-trip **bit-equal**；D2（S' tables）／D3（S' 但 truncated full tables）皆 finite；D2 vs D3 relL2 0.34。**low layout 與 full layout 嘅 text rows 相同（cos diff 0.0）但 audio rows（30..444）唔同（cos diff 0.486、sin diff 0.110）**——`PackedLayout` audio positions 由 target w_grid（即 video frame grid）決定 → 2/3 grid 嘅 self-consistent 表會令 audio RoPE rows 唔同（temporal／audio geometry 被間接改變）。**B**（`p91_probe_b.py`）：low tables finite（v_rms 1.35）、full-table-first-Sp control finite；跨表一致。**C**（`p91_probe_c.py`，mock lib、torch CPU）：spectral step 嘅 float32 cast／audio detach：**audio velocity 每步 bit-equal 全量 model_step**、output shapes (1,24,2,6,12)／(1,32,2,3)、`resets [48, 28, 48]`、`uploads cos len [28,28,48,48]`。**E**（`p91_probe_e.py`）：input-side down/up-sample shape／dtype 正確（rows_low (16576,96) f32、constant preserved 0.0、embed(0) full/low finite、corr 0.378）。**首次 CPU probe**（`p91_cpu_so_reset_probe.py`）：open 11 s；reset 37740→17020→37740 accepted（21→12→17 ms；ws 2,806.9→2,019.7→2,806.9 MiB）；embed 0（37296→16576 rows）；forward 24.6／7.6／24.4 s。**冇 segfault／timeout／reset／Oops／OOM／host RAM 壓力**（MemAvailable 全程 29,063–29,376 MiB）。 |
| **結論／root cause 判定** | 排除：p10_reset(S')／switch-back state 損壞（A／D bit-exact）、S' tables 錯（B／D finite、self-consistent）、spectral I/O bookkeeping／audio detach（C）、input-side reshape（E）。**最可能剩餘解釋＝演算法**：2/3 grid（ρ_N 0.444／σ_S 0.451）對 model 係 OOD（NIMNIM SPECTRAL_M31.md §1f：「relL2 on early-step velocities will NOT be small and must not be used as a gate」），前 2 步 velocity 偏差令 trajectory 分歧，step 2 起 full-res 已無力修正（relL2 1.11、cos 0.31＝幾乎正交）；**audio 經 shared attention 被捲入**（audio rows 在 low layout 亦被重建）→ 唔再 bit-identical。**但未直接證明**（冇 spectral forward 輸出 dump 對照；本階段不再跑 GPU run）。**→ on 品質未達 gate；不可預設 default；speed 未驗。** |
| **下一步（Phase 92 建議）** | (1) 決定性診斷：1-step 對照（off vs on step 0 同 x_v／sigma：dump velocity；先驗證 ／ 2/3-grid forward 嘅 velocity 與 full-res 有多大差異；再檢查 beta 的「低解析→升採樣」是否應該改為「只在 latent 空間做低頻、或 DDIM 式 noise schedule」）；(2) 若按 NIMNIM fallback plan：on 改 0.5× grid 或 exact-subset position refinement、或改為「delay spectral 到步數更少／或用 calm alpha」；(3) perceptual plan（PSNR≥28/24 dB、SSIM／LPIPS、frame-stat bounds、5-frame previews）需在 relL2 gate 通過後才做（或用 latents→VAE decode 一次）；(4) speed 只在 on 通過後才跑（本階段冇跑）；(5) M3.1 失敗 → 檢視 M3.2 Block Cache、M2（xuan-serve／TE cache）、M4（XeTLA／ESIMD XMX）；(6) 若 owner 仍想要「更快的 8-step」：考慮混合方案（spectral 只做 step 0 或只做 video-only attention 唔碰 audio padding？）。 |

---

## 1. 背景／本階段目標（item 410）

- Phase 90（`XPU_PORT_PHASE90.md`）：p90 tree（p89 copy；runner a0e85412…、lib 7451dda5…、vendor b30098d1…、latents a211c114…、TE cache te_124f）；一次 gated E2E：DiT wall 218.970 s（forward avg 25,120.4 ms/step、attn 16,917.6／kv 3,422.1／mlp 3,405.4）、VAE wall 61.993 s、E2E 280.963 s；VRAM peak 24,491 MiB。
- NIMNIM（Phase 90 static，message `msg_61131b2a9968`）：M3.1 Spectral Tracing 可行性 **FEASIBLE as runner-only**（無新 device kernels；closed sidecar 接受可變 S；RoPE scale-covariant；res_multistep 唔改；γ=1）；sketch `patches/p11_spectral_p11run.patch`（base 5e63083b＝p74/75 copy）；host mirror `tests/test_spectral_host_py.py` 13/13；模型化節省 on ≈7.4–8.3 s/step→8-step wall ~179–180 s；gates：off byte-identical；on relL2≤2e-2 + audio bit-identical；speed ≤4e-2；perceptual plan 必要。
- **本階段（item 410）**：(1) reconcile/merge spectral 到 p90 tree copy（`/tmp/xuan-xpu-p91`）；記錄 patch／diff；靜態／host 測試（py_compile／AST／owner-venv import／NIMNIM test／p89 checks／CPU self-test）；(2) 先檢查 B70 baseline → **Run 1** gated `P11_SPECTRAL=on` 8-step DiT full cell（1344×768／124f／S=37740／seed 4242／`--stage dit`／`P10_VSCALE=2^-12`／default micro1／timeout 1200 s INT＋45 s grace／單 process／queue／handle／VRAM<28 GiB／monitor）→ 記錄 rc／wall／gate／timings／VRAM／host／power／temp／resets／health；latents vs p90 anchor：relL2／cos／maxabs／finite、audio 是否 bit-identical；quality gate on ≤2e-2；**crash／timeout／segfault／reset(0→1)／Oops／NaN／gate fail → 立即停手、不 retry、不跑 speed**；(3) **Run 2 `speed` 只在 Run 1 pass、quality gate、時間／安全許可**；(4) 收尾 B70 health（keep boot GPU idle owner healthy）；文件／交接（`XPU_PORT_PHASE91.md`、`xpu/phase91/patches/`、`samples/p91_spectral/`；未 commit；不傳私密資料）。

---

## 2. 設定（B70 `/tmp/xuan-xpu-p91`）

### 2.1 Tree 準備

- `rmdir /tmp/xuan-xpu-p91`（空目錄）→ `cd /tmp/xuan-xpu-p90 && tar cf - --exclude=__pycache__ . | (cd /tmp/xuan-xpu-p91 && tar xf -)`；核對 p90 tree md5（runner a0e85412、lib 7451dda5、p90_run_e2e.sh 21f22b73、p90_guard.sh 9b36db61、p6_layout b1218f16、anchor a211c114、TE 502e5330）。**p90 tree 未改**。
- p91 tree 內容：p90 tree 全部（`work/xpu/{phase11,phase8,phase6}`、`build/libp10dit.so` 7451dda5…、`vendor_snapshot/ComfyUI` b30098d1…、`runs/{p82_default_res8,e2e_default_124f,p89_vae_default_124f}`、`te_124f/`、`nimnim/`、`site/`、`src/`、`final/`…）＋ p91 新增（§2.4、§3）。

### 2.2  reconcile（唯一 code 改動）

- p90 tree `work/xpu/phase11/p11_run.py`（a0e85412）＝ p89 runner：p88 runner a9289b8c（p87 streaming mux ＋ P87.1 一行 fix）＋ p89「VAE toggle default-ON」flip（5 old→7 new 行，全部喺 vae toggle block）；同 5e63083b base（p74/75）嘅差異只在 imports（inspect／queue／threading）、VENDOR 行、vae toggle block／run_vae_stage 大段 —— **同 sketch 嘅 spectral hunks 完全唔重疊**。
- 做法：把 sketch（`p11_spectral_p11run.patch`）**套到 5e63083b 的 clean copy**（`git apply -p1 --check` OK；結果 md5 70a924d7…），再用 script 將 spectral hunks 逐段 anchor 到 a0e85412：`--spectral` 選項（`choices=[None,"off","on","speed"]`，help 文字去掉「Static sketch, unvalidated.」字樣數行）、`spectral_mode`（`args.spectral or os.environ.get("P11_SPECTRAL","off").lower()`）、2b state builder（`_plan = {"on": [(0,2,2/3)], "speed": [(0,3,0.5)]}`；`hl/wl = max(2, int(lat_h*f)//2*2)` → 32×56／24×42；`L.PackedLayout(Ltext, latent_t, hl, wl, audio_t)`、`rope_cos_sin`、segments offsets、S'）、`mod_segments_for(sigma_v, lay=None)`（`lay = lay or layout`；兩個 `layout.segments` → `lay.segments`）、`cur_reset["S"] = S` after reset、`model_step_spectral`（downsample via `F.interpolate(..., size=(hl,wl), mode="bilinear", align_corners=False)`；patchify；embed 0/1；`mod_segments_for(ts, st["layout"])`；upload（st cos/sin）；forward（st va..vb／st aa..ab）；`raw_v_low = -unpatchify_video(...16,28...)`；upsample `F.interpolate(..., size=(lat_h,lat_w), mode="bilinear", align_corners=False)`；audio 同 model_step；`except → model_step()`）、`model_step_auto(x_v_c, x_a_c, sigma_v, si)`（if st is None：若 `cur_reset["S"] != S` reset full S；`model_step(...)`；else `model_step_spectral(...)`）、2 個 dispatch 位改 `model_step_auto(x_v, x_a, sigma, i)`、`cur_reset["S"] = S` init。
- 結果：p91 runner md5 **4f4c518a8a64099c71d900882eecd1a6**；diff **5 removed／116 added**（`p91_spectral_reconciled_p11run.diff`；`git apply --check` on `.p90.orig` copy + apply → md5 4f4c518a ✓）。`.p90.orig`＝a0e85412 保留。**off path＝原 model_step（inert）；VAE／streaming／P87.1 區塊 byte-identical。**
- 發現：**冇**其他 p11_run.py 副本喺 work/xpu（只有 `work/xpu/phase11/p11_run.py`；`phase11/p11_run.py`（5e63083b）同 `scratch_patch/p11_run.py` 係 tree 裡帶入嘅舊副本，非 runner 路徑）。p6_layout `b1218f16…` 未改（`PackedLayout` 接受 reduced dims；S'=17020/9768 由 `PackedLayout(Ltext, latent_t, hl, wl, audio_t)` 直接計出）。

### 2.3 靜態／host 測試（CPU only；無 GPU kernel）

- `p91_guard.sh` → **GUARD: PASS**（輸出 `p91_guard.out`）：md5 identity ×15；AST／py_compile；stages；p89 default-ON literals；P87.1 binding order（i_def < i_bind < i_wrap < i_call）；fail-closed literals ×5；spectral literals（default off／`--spectral` choices／`model_step`×1＋`model_step_spectral`×1＋`model_step_auto`×1／dispatch×2／`mv, ma = model_step(...)`×0／fail-closed except ×1／`return model_step(x_v_c, x_a_c, sigma_v)`×2（fallback＋full-res branch）／bilinear×2／align_corners=False×2）；runner script 靜態（`unset P11_ATTN_MICRO`、`unset P11_VAE_STREAM_MUX`、`unset P11_SPECTRAL`＋`export P11_SPECTRAL="$SPEC"`、`P10_VSCALE="${P10_VSCALE:-0.000244140625}"`、`timeout -k 45 --signal=INT`、`--stage dit`×1、冇 `--stage all`／skip-vae、gate fail on `spectral step failed`、gate 要求 `spectral mode=$SPEC:` line、`bash -n`）；vendor snapshot import（`on_chunk_finalize` kwarg）；**NIMNIM `test_spectral_host_py.py` 13/13 PASS**（`ALL TESTS PASSED`）。
- `p89_static_runner_check.py`（p91 tree）：p89 toggle 語意（unset→ON、`"0"`→OFF、`"1"`→ON、mixed、empty）、P87.1 binding order、fail-closed paths、vendor hook、AST 全 **OK**；只有 **2 個 diff-vs-p88 scope checks FAIL**（因 p91 runner 多咗 spectral patch，屬預期；guard 明確 scope 佢哋；p89 toggle block 亦 byte-identical 對 p90 base）。
- `p91_selftest_runner.py` → **PASS**（`SELFTEST-RUNNER: PASS`）：static 13 checks ＋ CPU mock-lib self-test（torch CPU、**零 XPU tensor**、synthetic cell 6×12、latent 2 frames、S=48）28 checks：off＝spectral_states {}／1 reset（S）／full-S uploads／4 full-res forwards／無 spectral print；on＝state steps 0-1／fwd [S'-6-6×2, S-6-6×2]／resets [S, S', S]／cur_reset ends S／output (1,24,2,6,12) finite／無 fallback line／**audio velocity step 0 bit-equal full-res／audio latents bit-equal**；speed＝steps 0-2 reduced、step 3 full；fail-closed frozen：fallback line printed＋full-res forward count 3＋finite；real-cell grid 32×56→17,020、24×42→9,768、full 37,740。

### 2.4 gated runner `p91_run_spectral.sh`（md5 32cf4b87…）

- 同 p90 script 同一安全包絡：baseline clean（resets＝oops＝oom＝zombies＝0 否則 exit 4 唔跑）；2 s xpu-smi sampler（`mon.log`）＋ 2 s host MemAvailable sampler（`host_mem.log`）；before／after gate snapshots；`timeout -k 45 --signal=INT 1200`；**單一** `p11_run.py --stage dit` invocation（冇 retry loop）；`P11_SPECTRAL` 由 script 設（`unset P11_SPECTRAL; export P11_SPECTRAL="$SPEC"`）；`P11_ATTN_MICRO`／`P11_VAE_*`／`P10_USE_FUSED_*`／`P86_VAE_DECODE_PROF` unset。
- 額外 gate（vs p90）：`rc_dit=0`／`stopping after latents`／`final_latents.pt` 有／log 有 `finite=True/True`／log 無 `Traceback|Error|FAILED`／（on|speed）log 要有 `^\[orch\] spectral mode=$SPEC:`／**唔可以有 `spectral step failed`（fail-closed line → gate FAIL）**；latents sha256 只在 `off` 時對 anchor（on／speed 預設同 anchor 唔同）；`RESET/OOPS/OOM/ZOMBIES before vs after`；`GATE: PASS/FAIL`；唔 retry。

---

## 3. Run 1（唯一 gated GPU run）`spectral_on_124f`

### 3.1 命令與環境

- `cd /tmp/xuan-xpu-p91 && bash ./p91_run_spectral.sh spectral_on_124f 1200 8 res_multistep on`（script 4+1 args：tag、timeout 1200 s、steps 8、sampler、spectral `on`）。
- export：`PYTHONUNBUFFERED=1`、`P87_VENDOR=/tmp/xuan-xpu-p91/vendor_snapshot/ComfyUI`、`P10_VSCALE=0.000244140625`（2^-12）、`P11_SPECTRAL=on`。unset：`P11_ATTN_MICRO`（→ lib default micro1）、`P11_ATTN_MICRO_ALIAS`、`P11_ATTN_MICRO_CHUNK`、`P10_USE_FUSED_KV/MLP`、`P86_VAE_DECODE_PROF`、`P11_VAE_*`、stray `P11_SPECTRAL`。
- cell：`--frames 124 --width 1344 --height 768 --steps 8 --sampler res_multistep --seed 4242 --nlayers 50 --chunk 0 --dit-lib /tmp/xuan-xpu-p91/build/libp10dit.so --name xuan_p91_spectral_on_124f`；`--stage dit --te-dir te_124f --out-dir runs/spectral_on_124f/out`。
- env snapshot：`samples/p91_spectral/runs/spectral_on_124f/env_snapshot.txt`（runner 4f4c518a／.p90.orig a0e85412／lib 7451dda5／TE hashes／anchor a211c114／python 2.15.0+xpu）。

### 3.2 rc／gate

- `rc_dit=0`；**`GATE: PASS (rc_dit=0, resets 0->0, oops 0->0, oom 0->0, zombies 0->0)`**；console：`STAGE dit: rc=0 wall=182.264018984 spectral=on`、`latents sha256=f3827ab5d5d51a34698c4ebe0ef2ed6057ac7af880ad1c43aacde0625eb9c1d3`、`DiT wall (spectral=on) = 182.264018984`。
- log 行：`[orch] spectral mode=on: steps 0-1 S'=17020 grid 32x56`；每步 `finite=True/True`；`sampling done in 168.5s; final latents video (1, 24, 37, 48, 84) audio (1, 32, 2, 207) finite=True/True`；`--stage dit/--skip-vae: stopping after latents (timings_dit.json saved)`；**冇** `spectral step failed`、冇 traceback／Error／FAILED。

### 3.3 Timing 明細（vs Phase 90 DiT）

| 階段 | 項目 | 值（spectral on） | 對照 p90 |
|---|---|---|---|
| DiT（wall **182.264 s**） | dit_load_s | 11.981 s | 13.345（−1.36，page-cache 暖） |
| | text_refiner_s | 0.731 s | 0.722 |
| | p10_reset_s／p10_mem_mib | 0.022 s／[18,470.8, 2,808.2, 21,279.1] | 0.022／同 |
| | sampler_s | **168.530 s** | 203.878（−35.35） |
| | **forward_ms** | **[7,672.3, 7,490.8, 25,132.9, 25,095.4, 25,132.4, 25,141.1, 25,154.5, 25,156.2]** | 25,120.4 avg |
| | attn_ms | [3,846.9, 3,863.1, 16,873.4, 16,914.9, 16,949.8, 16,948.7, 16,957.1, 16,953.9] | 16,917.6 avg |
| | kv_ms | [1,654.1, 1,529.7, 3,406.9, 3,411.0, 3,410.9, 3,412.4, 3,414.1, 3,421.0] | 3,422.1 |
| | mlp_ms | [1,535.1, 1,491.9, 3,432.7, 3,400.3, 3,401.9, 3,408.4, 3,413.0, 3,411.3] | 3,405.4 |
| | final_ms | [38.5, 33.9, 84.3, 82.9, 82.8, 81.9, 82.4, 82.7] | 90.3 avg |
| | embed_ms | [83.0, 79.7, 181.5, 180.4, 181.2, 181.0, 180.5, 180.1] | 180.3 avg |
| | upload_ms | [41.1, 14.5, 94.7, 31.4, 31.6, 31.3, 31.3, 31.3] | 39.0 avg |
| | 合計檢查 | forward sum 165.976＋final 0.580＋embed 1.247＋upload 0.408＋~0.32＝sampler 168.530 ✓ | |
| | forward avg（8） | **20,498.1 ms/step**；spectral 2 步 avg 7,581.6；full 6 步 avg 25,135.4 | −4,622.3/step |
| | total_before_vae_s | 181.332 s | 218.023 |
| | latents sha256 | **f3827ab5d5d51a34698c4ebe0ef2ed6057ac7af880ad1c43aacde0625eb9c1d3** | anchor a211c114（唔同，預期） |

### 3.4 品質 gate（**FAIL**）

- `p91_latent_cmp.py runs/p82_default_res8/out/final_latents.pt runs/spectral_on_124f/out/final_latents.pt 0.02`（CPU；`latent_cmp.json`）：
  - **video_latent**（1,24,37,48,84）：relL2 **1.1118**、cos 0.3099、maxabs 5.853、meanabs 1.008、anchor_rms 1.1463→run_rms 1.0159、norm 2168.78→1922.09、finite true、bit_equal false；per-latent-t relL2 1.076–1.178（均勻）。
  - **audio_latent**（1,32,2,207）：relL2 **0.6942**、cos 0.7676、maxabs 1.546、meanabs 0.277、anchor_rms 0.5106→run_rms 0.5282、finite true、**bit_equal false**。
  - gate：`gate_video_relL2 = FAIL`（門檻 2e-2）、`gate_audio_bit_identical = NOTE:not bit-identical`、`gate_finite = PASS`。
- `p91_latent_from_logs.py`（每步 x_v／x_a rms）：「x_v rms ratio」1.0156, 1.0365, 1.0164, 1.0154, 1.0139, 1.0081, 0.9811, 0.8862；x_a rms numeral 極貼 anchor（step 0 0.9765 vs 0.9756；step 7 2.1127 vs 2.0424）。
- **fail-closed fallback 冇觸發**（log 冇 `spectral step failed`）；**冇 NaN**（每步 finite）。
- 解讀：video 幾乎正交（cos 0.31）→ 前 2 步 low-grid velocity 嘅偏差大到 trajectory 分歧，step 2 起 full-res 無法修正；audio 經 shared attention 被捲入（relL2 0.69）→ 即使 audio code path 唔變亦唔 bit-identical。

### 3.5 Monitor／資源

- `mon_summary.json`（2 s xpu-smi 81 samples＋host 92 samples）：**VRAM peak 25,150 MiB**（top3 24,791／24,977／25,150；avg 22,677.3）；**host avail min 27,664 MiB**（max 29,273）；**power peak 399 W**（avg 339.8）；**core 68 °C／mem 74 °C**；util peak 100 %（avg 93.1 %）。
- **VRAM 25,150 MiB＝24.56 GiB <28 GiB ✓（餘 ~2.9 GiB）；≤25.0 GiB ✓**（spectral step 嘅 reduced ws 2,019.7–2,021.0 MiB 比 full 2,806.9–2,808.2 細；peak 唔升反而係 full-S step 2 後）。host RAM headroom ~27 GiB。單 process／queue／handle ✓。

### 3.6 Gates／health

- baseline（22:21:28Z）：resets 0／oops 0／oom 0／zombies 0／healthy 3／avail 29,288 MiB／util 0／58 W／41/42 °C／GPU 228 MiB（nodata 1）／leftover 0。
- after_dit（22:24:31Z）：0/0/0/0／healthy 3／avail 29,193／82 W／58/70 °C／415 MiB／leftover 0。
- `RESET 0→0 OOPS 0→0 OOM 0→0 ZOMBIES 0→0`；healthy 3→3。
- 收尾（22:53:26Z）：resets 0／oops 0／oom 0／zombies 0／healthy 3／util 0／59 W／43 °C core、48 °C mem／GPU idle 228 MiB／avail 29,063 MiB／nodata 1／leftover 0／uptime 17:59（連續、冇 reboot）。
- **0 事故（冇 segfault／timeout／reset 0→1／Oops／OOM／SSH hang）；0 retry；1 gated GPU run；timeout 1200 s INT＋45 s grace 未觸發。**

### 3.7 與 Phase 90 對照

| 版本 | DiT wall（load/refiner/sampler） | forward avg ms/step | E2E（含 VAE 61.7–62.0） | 備註 |
|---|---|---|---|---|
| p75 old_res8（MICRO=0） | 221.98 | 26,069.7 | — | DiT only |
| Phase 82 default（micro1） | 214.41（8.82/0.73/203.9） | 25,137.2 | — | DiT only；VRAM 24,491 |
| **Phase 90 default** | **218.970**（13.345/0.722/203.878） | **25,120.4** | **280.963** | 1 run；GATE PASS；byte-identical |
| **Phase 91 `P11_SPECTRAL=on`** | **182.264**（11.981/0.731/168.530） | **20,498.1**（spectral 2 步 7,582；full 6 步 25,135） | （若同 VAE 61.99 → **244.26 s**，進 M1 ≤245 −0.74 s、對 omni 267.57 −23.31 s）**但 quality gate FAIL → 唔可用** | 1 run；GATE PASS；**relL2 1.11／audio not bit-identical** |
| omni 官方 stack cold（Phase52） | 8-step bar 184 s | — | 267.57 | 含 TE＋load＋VAE；唔同口徑 |
| **Roadmap M1 目標** | ≤22.8 s/step | — | **≤245** | VRAM≤25.0 GiB、gold parity |

- **時間面**：DiT wall −36.71 s（−16.8 %）＝spectral 兩步各 −17.3／−17.6 s（模型預期每步 −16.8 至 −17.7 ✓ 命中；η≈1.0）；load 亦較 p90 少 1.36 s（page-cache）。
- **但如果睇 E2E 口徑**：on 若成立＝DiT 182.26＋VAE 61.99＝244.26 s → 對 omni 267.57 −23.3 s、M1 ≤245 差 −0.74 s（勉强達）；**現時品質 gate FAIL，唔成立**。

---

## 4. CPU-side 診斷（owner 批准；host tensors only；單 process；冇 torch.xpu tensor；VRAM idle 228 MiB；resets 0、Oops 0、healthy 3）

> 邊界（owner `msg_55bfc546d425`）：只做 host-tensor 診斷；唔跑 full 8-step／speed GPU run；單 process；VRAM idle；resets 0／Oops 0／healthy 3；host RAM 全程監控；最多必要幾次 host forward；任何 anomaly 立即停手。**本 phase 不再跑任何 full 8-step／speed GPU run。**

### 4.1 第一次 CPU probe（`p91_cpu_so_reset_probe.py`；輸出 `samples/p91_spectral/probes/p91_cpu_so_reset_probe.out`）

- lib open 11.0 s；`p10_reset(37740)→forward`（24.6 s）→ `p10_reset(17020)→forward`（7.6 s；reset 12.1 ms；ws 2,019.7 MiB）→ `p10_reset(37740)→forward`（24.4 s）：全部接受，forward 正常回傳（該 probe 只印 timing／shape／finite，唔做 bit 對照——bit 對照見 §4.2 A）。該 probe 最初一版遇到 `p10_upload failed: M mismatch`（reset M=2、upload M=1），係 probe 自己 M 參數唔一致，已改為相同 M。

### 4.2 Probe A（`p91_probe_a.py`：reset 一致／state parity；P10_VSCALE 2^-12；valid mod_segments rows）

| call | 結果 |
|---|---|
| A1 clean full-S reset+upload+forward | finite（v_rms 1.394947、a_rms 0.931089）；blk 25,263 ms、attn 16,893、kv 3,492、mlp 3,443 |
| A1b 同 handle 再 reset+forward（固定輸入） | **bit-equal A1**（video＋audio relL2 0.0、maxabs 0.0）；blk 25,173、attn 16,984 |
| A2 `S'=17020` reset+upload+forward | finite（v_rms 1.363185、a_rms 0.998245）；blk 7,678、attn 3,917、kv 1,578、mlp 1,550；ws 2,021.0 MiB |
| A3 back to full-S reset+upload+forward | **bit-equal A1**（video＋audio）；blk 25,200、attn 16,999 |
| **判定** | **p10_reset(S') → forward → p10_reset(S) → forward 唔會損壞 state／卡數**（~1 s 級 reset；ws 正常 re-alloc；結果與 clean run 逐 bit 相同）。 |

### 4.3 Probe D（`p91_probe_d.py`：S' 表傳輸；round-trip 對照）

- D1 full-S full tables vs D4 full-S after S' round-trip：**bit-equal**（video＋audio；relL2 0.0）。
- D2 `S'=17020` with low-layout tables：finite（nonfinite 0；blk 7,647）；D3 `S'=17020` with first-Sp rows of full tables（wrong rows control）：finite（nonfinite 0；blk 7,561）；D2 vs D3 relL2 **0.3416**（tables 確實被讀）。
- **text rows 30 相同（cos diff 0.0）；audio rows（30..444）full vs low 唔同（cos diff 0.486、sin diff 0.110）**——audio positions 由 target w_grid（video frame grid 寬度）決定 → low layout 嘅 audio RoPE rows 不同（self-consistent 但唔等於 full layout）。probe B 同結論（low tables finite；跨表 control finite；corr 0.244 之類 output 差）。
- **判定**：S' 路徑係 well-formed（finite、內部一致），唔似係 OOB／truncation／table 錯。

### 4.4 Probe C（`p91_probe_c.py`，mock lib、torch CPU、real runner slices）

- off／on／speed 三種 mode 在 synthetic cell：outputs (1,24,2,6,12)／(1,32,2,3)、finite；video relL2 on vs off 0.08、speed 0.19（synthetic random cell，非 gate）。
- **audio：每步 velocity bit-equal on vs off、audio latents bit-equal on/off 與 speed/off**；audio path finite 且非零；on 嘅 step-0 audio velocity == off 嘅 step-0 audio velocity。
- on 嘅 fwd／upload／reset 序列：[forward 16, 16, 36, 36]、cos lens [28, 28, 48, 48]、resets [48, 28, 48]。
- **判定**：spectral step 嘅 float32 cast／audio detach／upsample dtype／patchify／unpatchify 喺 tensor bookkeeping 層面冇偏差。

### 4.5 Probe E（`p91_probe_e.py`：input-side reshape）

- `x_v_low` (1,24,37,32,56) float32；rows_low (16576, 96) float32 contiguous finite；raw_low／upsample back (1,24,37,48,84) float32 finite；constant field preserved（max diff 0.0）；`embed(0)` full 37,296 rows／low 16,576 rows 皆 finite；first-1000 corr 0.378（低解析 patch 係全解析 patch 嘅 mixture，row ordering 一致）。

### 4.6 診斷結論（root cause 判定）

- **已排除**（probe 證據）：(i) p10_reset(S') + switch-back 損壞 lib state／K-V workspace（A/D bit-exact）；(ii) S' upload tables 錯（B/D finite、self-consistent、被讀）；(iii) spectral I/O bookkeeping 偏差（C：audio velocity bit-equal、dtype／shape 正確）；(iv) input-side reshape（E）；(v) fail-closed fallback 觸發（log 無 line；GATE PASS）。
- **最可能剩餘解釋＝演算法／模型 OOD**：2/3 grid（ρ_N 0.444、σ_S 0.451）嘅輸入對 model 係 out-of-distribution；前 2 步 stable 嘅 velocity 幾乎與 full-res 無關（relL2 1.11、cos 0.31 → 幾乎正交）；step 2 起 full-res 已無法拉回；**audio 經 shared attention 被捲入**（audio rows 喺 low layout 亦被重建 → 唔再 bit-identical）。NIMNIM SPECTRAL_M31.md §1f 已明言「relL2 on early-step velocities will NOT be small and must not be used as a gate」——本階段嘅最終「relL2 vs gold」正係呢個情況，而且「early-step approximation can pass relL2 while losing composition」嘅反面（fail）亦出現。
- **未直接證明**：冇 A/B 逐 step velocity dump 對照（本階段唔再跑 GPU run）；2/3 grid 上 model 嘅 velocity 品質未量。**「on 品質未達 gate」係事實；「root cause＝OOD 演算法」係最 defensible 嘅推論（唔係已證）。**

---

## 5. 限制／事故

- **Run 1 品質 gate FAIL**（video relL2 1.1118 vs 門檻 2e-2；audio relL2 0.6942、非 bit-identical）→ 依 task 規則停手；**Run 2 `speed` 冇跑**；**冇 perceptual（PSNR／SSIM／LPIPS/ previews）**（需先過 relL2 gate；且本 phase 唔跑 VAE decode／其他 GPU run）。
- **spectral on 嘅 DiT timing 係有效量測**（GATE PASS、rc=0、0 事故、0 fallback）：wall 182.264 s／forward 7,672＋7,491 ms／attn 3,855 avg／kv 1,592／mlp 1,514；VRAM peak 25,150 MiB（24.56 GiB）<28 GiB，host avail min 27,664 MiB，power 399 W、68/74 °C。
- **CPU-side probes**：host tensors only、單 process、VRAM idle 228 MiB、resets 0／Oops 0／healthy 3／OOM 0、host MemAvailable 全程 ≥ ~29 GiB（冇壓力／swap 0）。Probe 內 5 次 full forward + 2 次 S' forward 級（每次 ~25 s／7.6 s）；第一次 probe 有一個 mock-input 初版（text 全零 → NaN）＋一次 tvals 初版（全 0）——只係 probe 自己輸入嘅問題，已改為真實 mod_segments rows 後全部 finite／bit-exact；已記錄於 probe 輸出。
- **單次 run（n=1）**：dit_load 11.981（p90 13.345；page-cache 暖）；sampler 對照噪音 ~±0.3 s。
- **p90 anchor 仍係 `runs/p82_default_res8/out/final_latents.pt` a211c114…**（p90 E2E run 自己嘅 final_latents sha256 亦係 a211c114，未改）。
- `/tmp/xuan-xpu-p91` 保留（1.6+ GB；contains `runs/spectral_on_124f/out/final_latents.pt` 14.4 MB、probe outputs）。samples 只放 logs／timings／gate／latent_cmp／probe outputs（唔放 latents.pt）；**未 commit**；**冇傳私密資料**。
- 0 事故：冇 segfault／timeout／reset 0→1／Oops／OOM／SSH hang；0 retry；1 GPU run；收尾 B70 keep boot GPU idle owner healthy。

---

## 6. 下一步建議（Phase 92）

1. **決定性診斷（先做，唔係重跑 full run）**：1-step A/B（off vs on step 0、同 x_v／sigma）dump velocity 並量 relL2（期待 O(0.1–1)，如 NIMNIM 所述）；如巨大 → 證實 OOD。搵出係「2/3 grid 嘅 position/neighbor pattern」定係「bilinear 低通嘅 hf 保留」。可選 CPU-side（host tensors）做 1-step（full-S 25 s＋S' 7.6 s）。
2. **依 NIMNIM fallback plan**：on 改 0.5× grid（even-subset positions bit-exact）、或 exact-subset position refinement、或只做 step 0（1 步 spectral：省 ~17.5 s）；亦可以「video-only spectral、audio rows 保留 full layout」（改變 audio 唔同 rows 嘅問題）——但呢啲全部要新 patch＋新 gated run（唔喺本 phase）。
3. **Perceptual gates**（NIMNIM plan）：relL2 gate 過咗之後才 decode（`--stage vae` 一次、或現有 final_latents 唔再跑 GPU）；PSNR≥28/24 dB、SSIM／LPIPS、frame-stat bounds、5-frame previews。
4. **speed**：只在 on 通過後才跑（本 phase 冇跑）。
5. **唔應該預設開 `P11_SPECTRAL=on`**（目前只係 opt-in、default off；品質未達）。若 Phase 92 成功，才諗 default／owner 決定。
6. **平行路線**：M3.2 Block Cache（新設計；重用 KV／block）、M2 xuan-serve／Plato Keys（TE cache＋常駐服務，砍 load／TE）、M4 XeTLA／ESIMD XMX（取代 closed sidecar；最大但最長）。

---

## 7. 交付物（未 commit）

- `XPU_PORT_PHASE91.md`（本檔）；`xpu/phase91/patches/{p91_spectral_reconciled_p11run.diff, p91_guard.sh, p91_guard.out, p91_selftest_runner.py, p91_run_spectral.sh, p91_latent_cmp.py, p91_latent_from_logs.py, p91_probe_a.py, p91_probe_b.py, p91_probe_c.py, p91_probe_d.py, p91_probe_e.py, p91_cpu_so_reset_probe.py, test_spectral_host_py.py, README-PHASE91.md}`。
- `samples/p91_spectral/runs/spectral_on_124f/{gate.log, env_snapshot.txt, mon.log, mon_summary.json, host_mem.log, run_dit.log, rc_dit.txt, wall_dit.txt, latents_sha256.txt, latent_cmp.json, rms_from_logs.json, out/timings_dit.json}`、`samples/p91_spectral/runs/spectral_on_124f_console.out`、`samples/p91_spectral/probes/{p91_probe_a.out, p91_probe_b.out, p91_probe_c.out, p91_probe_d.out, p91_probe_e.out, p91_cpu_so_reset_probe.out, probe_a_reset_card_parity.json, probe_b_tables.json, probe_d_tables_full_roundtrip.json, p91_probe_*.py}`。
- B70：`/tmp/xuan-xpu-p91`（保留；含 `runs/spectral_on_124f/out/{final_latents.pt, timings_dit.json}`、probe outputs／scripts）；`/tmp/xuan-xpu-p90`／`p89`／`p88`／`p82`／`p75` 原樣保留；**未 commit、未改 owner／系統／容器、B70 開機 healthy（resets 0／healthy 3／GPU idle 228 MiB）**。
