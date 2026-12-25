# XPU 第九十二階段：套用 FIX-1 spectral patch、host tests、Stage A 1-step velocity A/B 診斷（eps0／low-band／hf split）（item 420）

日期：2026-12-26（CST 07:19–07:31；UTC 23:19–23:30）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p92`（由 `/tmp/xuan-xpu-p91` tar copy；**保留**）；`/tmp/xuan-xpu-p91`／`p90`／`p89`／`p88`／`p82`／`p75` 原樣保留未改 · NIMNIM 原檔唯讀（`SPECTRAL_P91_RC.md`、`patches/p11_spectral_p91fix_p11run.patch`、`tests/test_spectral_p91_py.py` 只讀；patch／test copy 至 p92 tree 與 `xpu/phase92/patches/`）· 未改 owner venv／`~/h3-intel`／系統套件／模型／容器 · 未 reboot/poweroff · **冇 build、冇改 C++、冇新 kernel**（lib 仍 7451dda5…）· GPU 動作＝**2 次 gated 1-step DiT run**（各 timeout 600 s INT＋45 s grace；單 process／queue／handle；VRAM<28 GiB；host RAM 監控；冇 retry）。
環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1、oneDNN 2026.1.1、owner venv torch 2.15.0+xpu、xpu-smi 2.2.0、uptime 18:25→18:34（連續、冇 reboot）。**pre-run baseline（07:24:43 CST / 23:24:43Z）：resets=0 / Oops=0 / OOM=0 / zombies=0 / healthy=3 / GPU idle 228 MiB / 59 W / 40/40 °C / host avail 29,373 MiB / leftover p11_run=0。**

> **本階段一句話**：把 NIMNIM FIX-1 patch（`p11_spectral_p91fix_p11run.patch`，md5 f1bad4b7…）**套到 p91 tree 的 copy（p92）**（`git apply -p1` 對 `.p90.orig` layout 的 `xpu/phase11/p11_run.py` 4f4c518a… **clean，8 hunks、offset 276**；p92 runner md5 **dafb1dc8…**；diff 12 removed／78 added：FIX-1 音頻 w-column 釘回 full-grid ＋ step0 模式 ＋ `P11_SPECTRAL_DUMP/COMP/DOWN` 旋鈕 ＋ **我加的最小 read-only dump instrumentation**：`xv_full_s<i>`、`ma_full_s<i>`、`xv_low_s<i>`、`ma_low_s<i>`，以及把 `vrows_low_s<i>` dump 的 `astype` bug 修好），guard：owner-venv `py_compile`／AST OK；NIMNIM `test_spectral_p91_py.py` **8/8 PASS**；舊 `test_spectral_host_py.py` **13/13 PASS**；p91 selftest **PASS**；新 p92 selftest **PASS**（FIX-1 音頻 RoPE rows bit-identical、dump 關＝輸出 bit-equal、dump 開只寫檔不改輸出、step0/DOWN=area/COMP=0.5 finite）。**Stage A 1-step A/B**（同 seed 4242／同 TE／同 cell／同 lib micro1；`--steps 1 --stage dit`；A＝`P11_SPECTRAL=off`、B＝`on`＋FIX-1；各開 dump）：**GATE PASS、rc=0、resets 0→0、Oops/OOM/zombie 0、healthy 3、0 fallback、冇 traceback／NaN**；step-0 forward **25,117.6 ms（off）→ 7,698.7 ms（on）**（attn 16,784.8→3,855.9、kv 3,481.8→1,666.9、mlp 3,421.9→1,540.1）；**ε₀＝relL2(mv_low, mv_full)＝1.3754**（cos **−0.5336**、maxabs 16.04、meanabs 2.62；rms 2.435→1.342）——**>0.15**；band split（full-grid tent LPF 到 reduced band）：**low-band relL2 1.3597（cos −0.495）、hf-band relL2 1.1925（cos −0.504）**，ε² 份額 88.7 % low／17.7 % hf／cross −6.4 %；ón 的 hf 能量只有 full 的 0.154（hf energy frac 0.078 vs 0.235；gradient ratio 0.286——同 tent LPF 自己）；**音頻 velocity relL2 0.1701、cos 0.9878、rms ratio 0.919**（水平速度幾乎不變；音頻 latent 仍非 bit-identical：off-vs-on latent relL2 0.240、cos 0.9728）。→ **依 NIMNIM 閘值：ε₀>0.15 → 記錄 floor、close M3.1**（speed 機制 −36.7 s／8-step、within 1 % of model 仍成立；quality 未達）；**冇跑 8-step／speed／VAE／perceptual**（Phase 92 只診斷）；**B70 收尾 health：resets 0／Oops 0／OOM 0／zombies 0／healthy 3／GPU idle 228 MiB／58 W／42 °C／avail 29,360 MiB／uptime 18:34**。**報告／patches／samples 已寫；未 commit。**

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 420）** | (1) FIX-1 patch 套到 p92 tree ＋ static／host tests（py_compile／AST／owner-venv import／NIMNIM 8/8／舊 13/13／selftest；P11_SPECTRAL default off；off path byte-identical；fail-closed）；檢查 NIMNIM RC 所需 DUMP／COMP 是否已支援（已支援；另加最小 read-only dump）。(2) **Stage A 1-step velocity A/B**（同一 input／seed／latents；最多 2 個短 gated runs；timeout 600 s INT＋45 s grace；單 process／queue／handle；VRAM<28 GiB；host RAM；monitor／gate；不 retry；不跑 8-step／speed／VAE／perceptual）→ ε₀、low-band／hf split、audio 統計、timing、VRAM、health。(3) 文件／交接（本檔、`xpu/phase92/patches/`、`samples/p92_spectral_diag/`；未 commit）。 |
| **p92 tree（B70 `/tmp/xuan-xpu-p92`，保留）** | `/tmp/xuan-xpu-p91` tar copy（排除 `__pycache__`；1.7 GB）。`work/xpu/phase11/p11_run.py` md5 **dafb1dc8…**（＝p91 4f4c518a ＋ FIX-1 ＋ dump；`p91_runner.before_fix1` 4f4c518a… 保留、`.p90.orig` a0e85412… 保留）；`build/libp10dit.so` **7451dda5…**（＝p82/p90/p91，**冇 rebuild**）；vendor snapshot b30098d1…；anchor `runs/p82_default_res8/out/final_latents.pt` a211c114…；TE cache te_124f cond.bf16 502e5330…；`p92_fix1_and_dump_p11run.diff`（576cc328…）、`p11_spectral_p91fix_p11run.patch`（f1bad4b7…）、`test_spectral_p91_py.py`（ddd348cf…）、`test_spectral_host_py.py`、`p91_selftest_runner.py`、`p92_selftest_runner.py`、`p92_run_ab1.sh`、`p92_ab1_metrics.py`、`sanity*.py`、runs `spectral_ab1_off`／`spectral_ab1_on_fix1`（含 dump／out）、`times` outputs。**冇 build、冇改 C++、冇改 p91/p90/p89/p82 tree、冇 commit。** |
| **FIX-1 patch／static** | NIMNIM patch 以 `--- pre2/xpu/phase11/p11_run.py` 相對 layout 產生（`git apply -p1` 需在含 `xpu/phase11/p11_run.py` 的 root）；套在 p91 runner（4f4c518a…，＝p90 anchor layout）：`git apply -p1 --check` → **8 hunks 全部 succeeded（offset 276 lines）**；apply → **dafb1dc8…**；未有 context 衝突／無需手動 adapt（除了下項 bug 修正）。內容檢查：FIX-1＝`lay.position_ids[aa_l:ab_l, 2] = layout.position_ids[aa_f:ab_f, 2]`（audio w column 釘回 full grid，附 audio offset assert）；spectral 其餘（reduced PackedLayout、grid 32×56、window `on`=(0,2,2/3)／`speed`=(0,3,1/2)／`step0`=(0,1,2/3)、CFG 單支、reset 切換、fail-closed `model_step(...)` fallback、bilinear out-of-place）保持。**Phase 89 VAE default toggles／streaming／P87.1 binding／p82 micro default／off path 不變**（selftest 證明 off 輸出 bit-equal、`P11_ATTN_MICRO` 不被讀）。`P11_SPECTRAL` default off（`os.environ.get("P11_SPECTRAL","off")`）。 |
| **DUMP／COMP 支援** | NIMNIM patch 已提供 `P11_SPECTRAL_DUMP=<dir>`（off：`mv_full_s<i>.f32`；on：`vrows_low_s<i>.f32` pre-upsample ＋ `mv_low_s<i>.f32` post-upsample）、`P11_SPECTRAL_COMP=<λ>`（hf 補償，default 0）、`P11_SPECTRAL_DOWN=bilinear|area`、`P11_SPECTRAL=step0`、`model_step(..., si)` passthrough。**Stage A 所需皆有**；**另加**最小 read-only instrumentation（default off，env-gated）：`xv_full_s<i>.f32`（off：step-0 video latent，用來證明 A/B 同 input）、`ma_full_s<i>.f32`／`ma_low_s<i>.f32`（音頻 velocity，用來量 audio relL2）、`xv_low_s<i>.f32`（on 的 latent）；以及修正 **`vrows_low_s<i>` dump 的 `astype` bug**（runner 內 `vrows` 是 torch tensor，原 `vrows.astype(...)` 會 AttributeError → 在 dump 分支被 `except` 接住 → `spectral step failed` → fail-closed full-res fallback；p92 selftest 在 mock-lib tensor 下重現；修正：`(vrows.numpy() if hasattr(...) and not ndarray else vrows).astype(np.float32)`）。p92 diff 相對 p91：**12 removed／78 added**（`p92_fix1_and_dump_p11run.diff`；`git apply -p1` 到 4f4c518a copy → dafb1dc8… ✓）。 |
| **Host tests（CPU only，冇 GPU kernel；B70 owner venv）** | `py_compile` OK；AST OK（`model_step(x_v_c,x_a_c,sigma_v,si)`／`model_step_spectral(...,st,si)`／`model_step_auto(...)`）。`test_spectral_p91_py.py`（NIMNIM，原檔未改）→ **ALL TESTS PASSED（8/8）**：t1 audio-anchor shift reproduced（w_high 36.158→35.654、delta 0.504 position units、max angle shift 0.504 rad、max cos diff 0.486＝probe D 0.486）、t2 FIX-1 音頻 RoPE angles bit-identical、t2b audio temporal 不變、t3 gain arithmetic、t4 hf-share bound、t5 COMP null-space、t6 step0 window。`test_spectral_host_py.py`（舊，原檔未改）→ **ALL TESTS PASSED（13/13，t1a–t3e）**。`p91_selftest_runner.py` → **SELFTEST-RUNNER: PASS**（off/on/speed/fail-closed 全部；on audio velocity bit-equal；real cell S'=17020／9768／S=37740）。`p92_selftest_runner.py`（新，static＋mock-lib CPU self-test）→ **SELFTEST-P92: PASS**：static 10 項（default off、choices、FIX-1 literals、knobs、p90 VAE toggles、P87.1、micro、AST、diff 12/78、VAE block 未動）；CPU：off＝1 reset／full S／無 print；on＝steps 0-1 S'／reset [S,S',S]；**FIX-1 host**：合成 cell 修前 audio max cos diff 0.5276 → 修後 **0.0**、text rows diff 0.0；runner 的 audio cos/sin rows 與 full layout **bit-exact**；step0 只 step 0 reduced；**dump-off 輸出 bit-equal（off／on）**；**dump-on 寫齊 7 個檔案**（`mv_full_s0`／`xv_full_s0`／`ma_full_s0`；`vrows_low_s0`／`mv_low_s0`／`xv_low_s0`／`ma_low_s0`）、size／finite 正確、ε₀ computed、**輸出與 dump-off bit-equal**；`DOWN=area`／`COMP=0.5` finite；`model_step_auto` 走通。輸出存 `samples/p92_spectral_diag/hosttests/`。 |
| **A run（`spectral_ab1_off`）** | `cd /tmp/xuan-xpu-p92 && bash ./p92_run_ab1.sh spectral_ab1_off 600 1 res_multistep off`：`--stage dit --te-dir te_124f --frames 124 --width 1344 --height 768 --steps 1 --sampler res_multistep --seed 4242 --nlayers 50 --chunk 0 --dit-lib …/libp10dit.so`；env `P10_VSCALE=2^-12 P11_SPECTRAL=off P11_SPECTRAL_DUMP=runs/spectral_ab1_off/dump`（COMP/DOWN unset＝0/bilinear；P11_ATTN_MICRO unset→lib default micro1；P11_VAE_* unset）。**rc=0、wall 36.705 s（dit_load 9.448／refiner 0.722／sampler 25.535）；forward 25,117.6 ms（attn 16,784.8／kv 3,481.8／mlp 3,421.9／upload 92.0／embed 180.6／final 84.5）**；log：`sampler=res_multistep steps=1 … sigmas=[1.0, 0.0]`、`res_multistep step 0: sigma 1.00000 -> 0.00000; x_v rms 2.2065 x_a rms 1.0557 finite=True/True`、`finite=True/True`、`stopping after latents`。**GATE：script 寫 GATE: FAIL 只因 1-step off 的 latents sha256 be08db94… ≠ 8-step p90 anchor a211c114…（p91 script 的 off parity gate 是 8-step 專用；此 run 是 1-step，必然唔同）**；**健康 gate 全部 PASS**：resets 0→0／Oops 0→0／OOM 0→0／zombies 0→0、healthy 3→3、無 traceback／Error、`final_latents.pt` 有、finite line 有。**唔係 crash／timeout／reset**（rc=0；script 的 exit 1 是 parity gate，不是安全 gate）。dump：`mv_full_s0.f32`（14,321,664 B＝24·37·48·84·4）、`xv_full_s0.f32`（14,321,664 B）、`ma_full_s0.f32`（52,992 B＝32·2·207·4）。 |
| **B run（`spectral_ab1_on_fix1`）** | `bash ./p92_run_ab1.sh spectral_ab1_on_fix1 600 1 res_multistep on`：同上 cell／seed／lib；env `P11_SPECTRAL=on P11_SPECTRAL_DUMP=runs/spectral_ab1_on_fix1/dump`（含 FIX-1；COMP=0、DOWN=bilinear）。**rc=0、wall 18.980 s（dit_load 9.314／refiner 0.731／sampler 7.915）；forward 7,698.7 ms（attn 3,855.9／kv 1,666.9／mlp 1,540.1／upload 40.6／embed 81.4／final 38.9）**；log：`[orch] spectral mode=on: steps 0-1 S'=17020 grid 32x56`、`res_multistep step 0: … x_v rms 1.8422 x_a rms 0.9604 finite=True/True`、`finite=True/True`、`stopping after latents`；**冇** `spectral step failed`、冇 traceback。**GATE: PASS（rc_dit=0, resets 0->0, oops 0->0, oom 0->0, zombies 0->0）**；latents sha256 b5f325d1…（唔同於 anchor，預期）。dump：`mv_low_s0.f32`（14,321,664 B）、`vrows_low_s0.f32`（6,365,184 B＝96·16576·4）、`xv_low_s0.f32`（14,321,664 B）、`ma_low_s0.f32`（52,992 B）。 |
| **Stage A 指標（`p92_ab1_metrics.py`，CPU；`samples/p92_spectral_diag/runs/p92_ab1_metrics.json`）** | finite 全 true。**同 input 證明**：`xv_full_s0` 與 `xv_low_s0` **bit-equal**（relL2 0.0；rms 1.0005＝seed 4242 noise）。**ε₀（NIMNIM 定義 relL2(mv_low, mv_full)）＝1.3754**；video cos **−0.5336**、maxabs **16.04**、meanabs 2.62；rms mv_full 2.435→mv_low 1.342（0.551×）。**band split**（full-grid tent LPF〔bilinear→16×28→bilinear〕）：**low-band relL2 1.3597（cos −0.4950）**、**hf-band relL2 1.1925（cos −0.5040）**；full energy low 0.908／hf 0.235；on energy low 0.907／hf 0.078；rms full low 2.321／hf 1.181、on low 1.278／hf 0.376；ε² 份額 low 88.7 %／hf 17.7 %／cross −6.4 %；**on 的 hf rms／full rms＝0.154**；**參考**：`relL2(lpf(mv_full), mv_full)`＝0.4848（cos 0.878）、gradient ratio 0.286、`relL2(lpf(x), x)`＝1.138（input noise 本身幾乎全部係 hf）——即 tent LPF 自己會丟 48 % 的 mv_full（hf energy frac 0.485）。per-frame（t 0..36）relL2 1.35–1.41、cos −0.61..−0.50；per-channel relL2 1.05–1.89（mean 1.40）——**均勻**（唔係局部／少數 channel）。**音頻**：`ma_low` vs `ma_full` **velocity relL2 0.1701、cos 0.9878、rms 1.490→1.369（ratio 0.919）、maxabs 1.542、bit_equal false**；1-step 終端 audio latent off-vs-on relL2 **0.240**（cos 0.9728）；video latent off-vs-on relL2 1.518（cos −0.364）。**identity 檢查**：off 的 final video == noise − mv_full（relL2 0.0）；audio == (noise_a − ma)/4（0.0）；on 的 audio == (noise_a − ma_low)/4（0.0）。 |
| **與 NIMNIM 閘值對照** | 三個閘值帶：ε₀≤0.05 → compounding／residual 分支；0.05–0.15 → gray（band split 決定）；>0.15 → **record floor／close M3.1**。本量測 **ε₀ 1.375（比 >0.15 高一個數量級）**、**low-band 1.360（>0.10 → fundamental）**、hf-band 1.193（不比 low-band 小，反而相若）→ **落在「ε₀>0.15」＋「low-band>0.10 fundamental」**：1-step 近似本身已經超出任何可達預算；**唔存在** COMP λ 補償可救（COMP 只補 blind-band＝hf，而低頻誤差係主因：ε² 88.7 % 來自 low band；且連 hf 都係反相關）。**per-step approximation 的 floor 已直接量到**（先前只係從 8-step relL2 反推估 ε₀ 0.2–0.5；實測 1.375 → 對應 implied gain G＝1.1118/1.375≈0.81〔<1〕，即 8-step relL2 唔再係簡單放大，而係 2 個 spectral steps 已把方向拉反（cos −0.53）後續也回不去）。 |
| **資源／健康** | **VRAM peak**：off run **23,779 MiB**（top3 23,593/23,593/23,779、avg 18,798）；on run **22,983 MiB**（avg 14,211）→ 兩者 **<28 GiB ✓**、≤25.0 GiB ✓；**host avail min**：off 27,871 MiB（max 29,335）、on 28,158 MiB（max 29,268）→ headroom ~27 GiB；**power**：off peak 396 W（avg 271）、on 370 W（avg 175）；**temp**：off core/mem 62/62 °C、on 57/56 °C；util peak 100 %。baseline（23:24:48Z）：resets 0／oops 0／oom 0／zombies 0／healthy 3／avail 29,368／util 0／59 W／40/40 °C／228 MiB → after A（23:25:26Z）：0/0/0/0、healthy 3、avail 29,237、96 W、53/60 °C、228 MiB → after B（23:26:05Z）：0/0/0/0、healthy 3、avail 29,174、70 W、49/54 °C、228 MiB。**收尾（23:28:49Z）：resets 0／oops 0／oom 0／zombies 0／healthy 3／util 0／58 W／42/42 °C／GPU idle 228 MiB／avail 29,360 MiB／nodata 1／leftover 0／uptime 18:34。0 事故、0 retry、2 gated GPU runs；timeout 600 s 未觸發。** |
| **判定／下一步** | **ε₀＝1.375 > 0.15、low-band 1.360、hf 1.193 → 依 NIMNIM 閘值：record the floor and close M3.1**（spectral 的 8-step 品質唔可達；speed 機制仍成立：p91 8-step DiT 182.264 s＝−36.71 s／−16.8 %，within 1 % of model（7.4–8.3 s/step））；**M3.1 唔應 default-on**（default off 保持）；**Phase 93 建議**：(1) 若要速度，M3.1 只能作 **owner-accepted perceptual-only／opt-in**（先 decode＋PSNR/SSIM/LPIPS，且即使 perceptual 亦要睇 low-band 1.36 是否可見——OOD context loss 令低頻方向都錯，唔係只係 hf 補償可解）；(2) 實務路線：**M3.2 Block Cache**（重用 KV/block，唔改 token 數→唔引入 OOD）、**M2 xuan-serve／TE cache**（砍 load／TE）、**M4 XeTLA／ESIMD XMX**（取代 closed sidecar）；(3) 如 owner 想要「更快 8-step」：由 50-block 的 **attention/kv/mlp kernel 優化**（Phase 84–90 方向）而唔係 spectral 減 token；(4) **P50 的 186×/836× 放大也解釋 floor**：任何 per-step 近似（≥0.15）在 8-step 混沌系統必然飽和。 |
| **未做（依 task）** | **8-step／speed／VAE decode／perceptual** 全未跑（本階段只做 Stage A 診斷）；冇跑 optional B2（`P11_SPECTRAL_COMP=0.5` λ sweep）——因 ε₀ 1.375 已落 >0.15 帶，COMP 唔會改變 verdict（且 COMP 只動 hf）；**未改 default（P11_SPECTRAL 仍 off）**；**未 commit**。 |

---

## 1. 背景／本階段目標（item 420）

- Phase 91（`XPU_PORT_PHASE91.md`）：p91 tree 的 `P11_SPECTRAL=on` 8-step run（spectral_on_124f）GATE PASS、DiT wall 182.264 s（−36.71 s vs p90），但品質 FAIL：video relL2 1.1118／cos 0.3099、audio relL2 0.694／非 bit-identical；CPU probes 排除 reset/state/tables/IO/input-reshape → 只剩演算法 OOD 假設。Phase 91 冇跑 speed。
- NIMNIM 根因（`/home/node/.orca/bots/nimnim/xpu-dit-attn-flash/SPECTRAL_P91_RC.md`，唯讀）：**混沌 OOD 放大為主 ＋ 唯一真缺陷 FIX-1**（reduced `PackedLayout` 的 audio w anchors 由自身 video grid 決定，令 414 個 audio tokens RoPE w phase 偏移 ~0.504 position units；audio-row max cos diff 0.486 與 probe D 相符）；閘門重校準：audio bit-identical 不可能（global attention）→ 改 bounded delta；relL2 2e-2 gate 在任何有意義 N 縮減下數學上不可達（需 ε₀≤0.004–0.008）；現實 M3.1 gate 是 **perceptual-only**（需 owner 決定）。Phase 92 = **Stage A 1-step velocity A/B**（off vs on+FIX-1）量 ε₀ 及 low-band/hf split；閘值：ε₀≤0.05 → compounding／residual 分支；0.05–0.15 → band-split；>0.15 → 記錄 floor。
- **本階段（item 420）**：(1) FIX-1 patch 套到 p92 tree copy（不改 validated tree／worktree／bot-2／NIMNIM 原檔、不 commit）；static／host tests（py_compile／AST／owner-venv import／NIMNIM 8/8／舊 13/13；P11_SPECTRAL default off；off path byte-identical；fail-closed）；檢查 DUMP／COMP 支援，必要時加最小 env-gated dump；(2) **Stage A 1-step A/B**（最多 2 個短 gated runs；timeout 600 s INT＋45 s grace；單 process／queue／handle；VRAM<28 GiB；host RAM；monitor／gate；不 retry；crash／timeout／segfault／reset 0→1／Oops／NaN／SSH hang → 立即停手）→ ε₀／low-band／hf split／audio 統計／timing／VRAM／health；**不跑 8-step／speed／VAE／perceptual**；(3) 文件／交接（Phase 93 建議；owner quality policy 待定）。

---

## 2. 設定

### 2.1 Tree（B70 `/tmp/xuan-xpu-p92`，由 p91 tar copy）

- `cd /tmp/xuan-xpu-p91 && tar cf - --exclude=__pycache__ . | (cd /tmp/xuan-xpu-p92 && tar xf -)`（1.7 GB）；核對：runner 4f4c518a…、lib 7451dda5…、`.p90.orig` a0e85412…、anchor a211c114…、TE 502e5330…。**p91／p90 tree 未改**（收尾 md5 覆核：p90 runner a0e85412、p91 runner 4f4c518a）。
- 新增：`p11_spectral_p91fix_p11run.patch`、`test_spectral_p91_py.py`（copy 自 NIMNIM，原檔唯讀）、`p91_runner.before_fix1`（＝4f4c518a；另一份在 `work/xpu/phase11/p91_runner.before_fix1`）、`p92_fix1_and_dump_p11run.diff`、`p92_selftest_runner.py`、`p92_run_ab1.sh`、`p92_ab1_metrics.py`、`sanity*.py`、`runs/spectral_ab1_{off,on_fix1}/`（含 dump、out、gate、mon、log）、`runs/p92_ab1_metrics.json`、`runs/p92_ab1_sanity.out`、`runs/p92_final_health.txt`、`p92_test_*.out`。

### 2.2 FIX-1 patch 套用與內容

- NIMNIM patch 的 header 是 `--- pre2/xpu/phase11/p11_run.py` / `+++ post/xpu/phase11/p11_run.py`（相對 root，含 `xpu/phase11/p11_run.py`）；在 `/tmp/xuan-xpu-p92` 直接 `patch -p1` 會找不到 file（因為 tree root 係 `work/`）。做法：在 local scratch 建 `pre2/xpu/phase11/`（放 p91 runner）→ `git apply -p1 --check` → **8 hunks 全部 succeeded（offset 276 lines，即係 p90 的 5e6308→a0e854 差距）** → apply（結果 md5 569158fe…＝FIX-1 only）→ 再做「Phase 92 read-only dump＋vrows bug 修正」→ 最終 **dafb1dc8…**；複製上 p92 tree `work/xpu/phase11/p11_run.py`。
- FIX-1 內容（逐行檢查）：2b state builder 內，`seg_l`／`seg_f` 取 audio offsets、`assert (aa_l, ab_l) == (aa_f, ab_f)`、`lay.position_ids[aa_l:ab_l, 2] = layout.position_ids[aa_f:ab_f, 2]` 再 `L.rope_cos_sin`——**audio rows 的 w column 釘回 full layout**（text rows 本來相同；video rows 用 reduced 自己 on-trajectory 的 positions，不變）。**spectral 其餘邏輯保持**：`_plan` on／speed／step0；reduced PackedLayout；`mod_segments_for(ts, st["layout"])`；reduced embed/upload/forward；`-unpatchify_video`；bilinear upsample（out-of-place）到 full grid 後才入 scheduler；audio 路徑同 `model_step`；`except → model_step(...)` fail-closed；`model_step_auto` 的 reset 切換 S'／S。
- 額外 **Phase 92 最小 instrumentation（default off；env-gated；不改輸出）**：
  - `P11_SPECTRAL_DUMP=<dir>`（NIMNIM 已有）：off run `mv_full_s<i>.f32`；on run `vrows_low_s<i>.f32`＋`mv_low_s<i>.f32`。**p92 加**：off run 亦寫 `xv_full_s<i>.f32`（step-0 video latent）＋`ma_full_s<i>.f32`（audio velocity out_a）；on run 寫 `xv_low_s<i>.f32`＋`ma_low_s<i>.f32`。全部 read-only、f32、寫喺 `model_step`／`model_step_spectral` return 之前；
  - **修正 vrows dump**：原 `vrows.astype(np.float32).tofile(...)` 在真 lib 下 `vrows` 是 torch tensor（`lib.forward` 回傳 tensor）→ AttributeError → 在 dump 分支被外層 `except` 接住 → 印 `spectral step failed` → fail-closed 全解析 forward（**會令 B run 變 full-res 而唔係 spectral！**）。p92 selftest 的 mock-lib 是 tensor → 重現；修正為 `.numpy()`（ndarray 則照用）。**此 bug 只存在於 dump 分支（未開 dump 時唔會觸發）**；本次 A/B 已驗證真 lib 下寫出正確大小的 `vrows_low_s0.f32`（6,365,184 B）。
  - `P11_SPECTRAL_COMP`／`P11_SPECTRAL_DOWN`（NIMNIM 已有；本次 A/B 未用＝0／bilinear）；`P11_SPECTRAL=step0` 可用（未跑）。
- `p92_fix1_and_dump_p11run.diff`（相對 p91 runner 4f4c518a 的 unified diff，`--- a/xpu/phase11/p11_run.py`）：12 removed／78 added；`git apply -p1` 到 4f4c518a copy → md5 dafb1dc8… ✓；`p11_run.p92.py.final` 同 md5（worktree patches 存檔）。
- Phase 89 VAE default toggles（3 default-ON＋timers OFF）、streaming、P87.1 binding、p82 micro default（runner 不讀 `P11_ATTN_MICRO`）、off path（`spectral_mode="off"` → `spectral_states={}` → 原 `model_step`）全部保留（static＋selftest 覆核）。

### 2.3 靜態／host 測試（CPU only；冇 GPU kernel）

| 測試 | 結果 |
|---|---|
| `python -m py_compile work/xpu/phase11/p11_run.py`（B70 owner venv） | OK |
| AST | OK；`model_step(x_v_c, x_a_c, sigma_v, si=-1)`、`model_step_spectral(x_v_c, x_a_c, sigma_v, st, si=-1)`、`model_step_auto(x_v_c, x_a_c, sigma_v, si)` |
| NIMNIM `test_spectral_p91_py.py`（原檔 ddd348cf…） | **ALL TESTS PASSED（8/8）**：t1 0.504 position units／0.486 cos diff（＝probe D）、t2 FIX-1 bit-identical angles、t2b temporal identical、t3 gain arithmetic、t4 hf-share bound、t5 COMP null-space、t6 step0 window |
| 舊 `test_spectral_host_py.py`（原檔） | **ALL TESTS PASSED（13/13，t1a–t3e）** |
| `p91_selftest_runner.py` | **SELFTEST-RUNNER: PASS**（off／on／speed／fail-closed；on audio velocity bit-equal；real cell 32×56→17020／24×42→9768／S=37740） |
| **`p92_selftest_runner.py`（新）** | **SELFTEST-P92: PASS**（41 行輸出）：static 10 項（default off、choices、FIX-1 literals、DUMP/COMP/DOWN/step0 knobs、p90 VAE toggles、P87.1、micro、AST、diff 12/78、VAE block 未動）；CPU：off（1 reset／full S／無 print）、on（steps 0-1 S'、reset [S,S',S]）；**FIX-1 host** 合成 cell：修前 audio max cos diff 0.5276 → **修後 0.0**（text rows 0.0）；runner states 的 audio cos/sin rows 與 full layout **bit-exact**；step0 只 step 0 reduced、reset [S,S',S]；**dump-off：off／on 輸出 bit-equal across runs**；**dump-on：7 個檔案寫齊**（`mv_full_s0`／`xv_full_s0`／`ma_full_s0`；`vrows_low_s0`／`mv_low_s0`／`xv_low_s0`／`ma_low_s0`）、size 3456/3456/3456/1536（合成 cell）、finite、ε₀ computed；**dump ON 輸出與 dump-off bit-equal**；`DOWN=area`／`COMP=0.5` finite、full-res shape、COMP 0.5 與 0 不同。 |

輸出檔案：`samples/p92_spectral_diag/hosttests/p92_test_spectral_p91_py.out`、`p92_test_spectral_host_py.out`、`p92_selftest_runner.out`、`p92_p91_selftest_runner.out`（worktree）；B70 p92 tree 亦留有 `p92_test_*.out`。**p91 樹的 selftest 在 p92 tree 仍 PASS**（p91_selftest_runner 讀 p92 runner、expect 舊 static literals 全中）。

### 2.4 gated 1-step script `p92_run_ab1.sh`（md5 6609b116…）

- 由 p91 script 改：`R=/tmp/xuan-xpu-p92`；**spectral 只收 off|on**（本階段 A/B）；**強制 `P11_SPECTRAL_DUMP`**（`DUMP=${6:-$RUN/dump}`；`unset P11_SPECTRAL_DUMP P11_SPECTRAL_COMP P11_SPECTRAL_DOWN` 後 export）；env snapshot 記 `P11_SPECTRAL_DUMP`／COMP/DOWN unset；runner md5 行加 `p91_runner.before_fix1`；**`--steps "$STEPS"`**（本次 1）＋ `--sampler res_multistep --seed 4242 --frames 124 --width 1344 --height 768 --nlayers 50 --chunk 0`。
- 安全包絡同 p90/p91：baseline 必須 resets=oops=oom=zombies=0（否則 exit 4）；2 s xpu-smi sampler（`mon.log`）＋2 s host MemAvailable sampler；before／after gate snapshots；`timeout -k 45 --signal=INT 600`；**單一** `p11_run.py --stage dit`；冇 retry loop。Gate：rc=0、`stopping after latents`、`final_latents.pt`、`finite=True/True`、冇 `Traceback|Error|FAILED`；（on）有 `^\[orch\] spectral mode=on:`、冇 `spectral step failed`；RESET／OOPS／OOM／ZOMBIES before vs after；`GATE: PASS/FAIL`。
- **off 的 latents sha256 仍對 8-step anchor a211c114**（p91 規則）→ 1-step off 必然 FAIL（be08db94…）；該 FAIL **只係 parity gate，唔係安全或 spectral gate**（健康 gate 全部 PASS）。已記於下方；建議 p93 把該 parity gate 改為「只在 `steps==8` 時檢查」。

---

## 3. Stage A 1-step velocity A/B（2 個 gated GPU runs）

### 3.1 命令與環境

| run | 命令（`cd /tmp/xuan-xpu-p92`） | env（script 設定） |
|---|---|---|
| A（anchor，`spectral_ab1_off`） | `bash ./p92_run_ab1.sh spectral_ab1_off 600 1 res_multistep off` | `P11_SPECTRAL=off P11_SPECTRAL_DUMP=/tmp/xuan-xpu-p92/runs/spectral_ab1_off/dump P10_VSCALE=0.000244140625`；`P11_SPECTRAL_COMP/DOWN` unset（＝0／bilinear）；`P11_ATTN_MICRO` 等 unset（lib default micro1）；`P11_VAE_*` unset；`P87_VENDOR=/tmp/xuan-xpu-p92/vendor_snapshot/ComfyUI` |
| B（on＋FIX-1，`spectral_ab1_on_fix1`） | `bash ./p92_run_ab1.sh spectral_ab1_on_fix1 600 1 res_multistep on` | 同上但 `P11_SPECTRAL=on`、DUMP=`…/spectral_ab1_on_fix1/dump` |

- cell：`--frames 124 --width 1344 --height 768 --steps 1 --sampler res_multistep --seed 4242 --nlayers 50 --chunk 0 --dit-lib /tmp/xuan-xpu-p92/build/libp10dit.so`；`--stage dit --te-dir te_124f`。**兩 run 同 input**：seed 4242 → noise_v／noise_a 相同（`xv_full_s0` 與 `xv_low_s0` bit-equal，rms 1.0005；audio 初始 x_a 相同，`audio_carry=official`、`audio_scale=4.0`）。runner md5 dafb1dc8…、p91 backup 4f4c518a…、`.p90.orig` a0e85412…、lib 7451dda5…、TE 502e5330…（env_snapshot 有記）。

### 3.2 rc／gate／log

| | A（off） | B（on＋FIX-1） |
|---|---|---|
| rc_dit | 0 | 0 |
| wall_dit | 36.705 s | 18.980 s |
| gate（健康） | resets 0→0／Oops 0→0／OOM 0→0／zombies 0→0、healthy 3→3、faithful log、冇 traceback | 同上 |
| `GATE:` 行 | **FAIL** — 只因 `off: DiT latents sha256 != a211c114 anchor`（1-step vs 8-step anchor；**非安全／spectral gate**；script exit 1） | **PASS (rc_dit=0, resets 0->0, oops 0->0, oom 0->0, zombies 0->0)** |
| latents sha256 | be08db94942040137fb86aeeb01bd6d8e5de4058434f4b65b0dd85376d3d4a6f | b5f325d103b06cbd881e2cd6d1f7943ec9832c46fcadbe5fddb287ba3e5440f5 |
| log 特徵 | `sampler=… steps=1 … sigmas=[1.0, 0.0]`；`res_multistep step 0: sigma 1.00000 -> 0.00000; x_v rms 2.2065 x_a rms 1.0557 finite=True/True`；`sampling done in 25.5s`；`--stage dit: stopping after latents` | `[orch] spectral mode=on: steps 0-1 S'=17020 grid 32x56`；`res_multistep step 0: … x_v rms 1.8422 x_a rms 0.9604 finite=True/True`；`sampling done in 7.9s`；`stopping after latents`；**冇** `spectral step failed` |
| dump | `mv_full_s0.f32` 14,321,664 B、`xv_full_s0.f32` 14,321,664 B、`ma_full_s0.f32` 52,992 B | `mv_low_s0.f32` 14,321,664 B、`vrows_low_s0.f32` 6,365,184 B、`xv_low_s0.f32` 14,321,664 B、`ma_low_s0.f32` 52,992 B |

### 3.3 Step-0 forward timing（vs Phase 91 8-step spectral steps）

| 項目 | A（off，full-res） | B（on，FIX-1） | 對照 Phase 91 |
|---|---|---|---|
| forward_ms | **25,117.6** | **7,698.7** | p91 spectral 7,672／7,491；full 25,120 |
| attn_ms | 16,784.8 | 3,855.9 | 16,918 avg；spectral 3,847–3,863 |
| kv_ms | 3,481.8 | 1,666.9 | 3,422；spectral 1,530–1,654 |
| mlp_ms | 3,421.9 | 1,540.1 | 3,405；spectral 1,492–1,535 |
| upload_ms | 92.0 | 40.6 | 39.0 avg |
| embed_ms | 180.6 | 81.4 | 180.3 avg |
| final_ms | 84.5 | 38.9 | 90.3 avg |
| sampler_s | 25.535 | 7.915 | — |
| dit_load_s／text_refiner_s | 9.448／0.722 | 9.314／0.731 | 13.345／0.722（p90）；11.981／0.731（p91） |
| p10_mem_mib [w, ws, total] | [18,470.8, 2,808.2, 21,279.1] | 同上（step 0 入 reduced 前計） | 同 |
| 節省 | — | **−17.42 s／step**（−69.4 %） | p91 8-step 每步 −17.5／−17.6 s；模型 7.4–8.3 s ✓ |

### 3.4 指標（`p92_ab1_metrics.py`；CPU；`runs/p92_ab1_metrics.json`）

- 全部 tensor finite=true。`xv_full_s0` vs `xv_low_s0` **bit-equal**（relL2 0.0；rms 1.0005）→ 兩 run 的 step-0 input 相同（同 seed）。
- **ε₀＝relL2(mv_low, mv_full)＝1.3754**；video cos **−0.5336**、maxabs **16.044**、meanabs 2.621；rms mv_full 2.4355 → mv_low 1.3422（0.551×）。
- **Band split**（full-grid tent LPF：bilinear 48×84→16×28→48×84，即 reduced grid 能表達的頻帶；f_lp＝lpf(mv_full)、f_hf＝mv_full−f_lp、g_lp＝lpf(mv_low)、g_hf＝mv_low−g_lp）：

| 量 | 值 |
|---|---|
| **low-band relL2**（g_lp vs f_lp） | **1.3597**（cos **−0.4950**） |
| **hf-band relL2**（g_hf vs f_hf） | **1.1925**（cos **−0.5040**） |
| full energy frac（low／hf） | 0.908／0.235 |
| on energy frac（low／hf） | 0.907／0.078 |
| rms（full low／hf、on low／hf） | 2.321／1.181、1.278／0.376 |
| ε² 份額（low／hf／cross） | 0.887／0.177／−0.064 |
| on hf rms／full rms | **0.154** |
| 參考：`relL2(lpf(mv_full), mv_full)` | 0.4848（cos 0.878）→ tent LPF 自己丟 48 % 的 full velocity（hf energy frac 0.485） |
| 參考：gradient ratio（mv 2.077→lpf 0.595）／input x 2.001→lpf 0.556（ratio 0.286／0.278） | 同一個 tent 的平滑行為 |
| 參考：`relL2(lpf(x), x)`（input noise） | 1.1384 → input 本身幾乎全是 hf |

- per-frame（latent-t 0..36）：relL2 1.35–1.41、cos −0.61..−0.50、low 1.35–1.40、hf 1.19–1.20（均勻）；per-channel relL2 1.05–1.89（mean 1.40）。
- **音頻**（`ma_low` vs `ma_full`）：velocity **relL2 0.1701、cos 0.9878**、rms 1.4896→1.3688（**ratio 0.919**）、maxabs 1.542、bit_equal false。（audio 路徑本身未改；差異來自 shared attention context 改變。）1-step 終端 audio latent off-vs-on relL2 **0.240**（cos 0.9728）；video latent off-vs-on relL2 1.518（cos −0.364）。
- **identity 檢查**：off 的 final video == noise − mv_full（relL2 0.0；rms 2.2065）；audio == (noise_a − ma)/4（0.0；rms 0.2639）；on 的 audio == (noise_a − ma_low)/4（0.0）。`xv_full_s0.f32`、`ma_full_s0.f32` 的實際內容正確（對應 real 輸出）。
- 備註：`vrows_low_s0.f32` 是 reduced grid tokens（16,576×96）的 raw velocity rows，其排版同 patchify 後的全解析 rows 不同（benign）；contingency check（`p92_ab1_sanity.out` sanity2）顯示佢同 `mv_low` 的關係並非直接（relL2 1.21），已確認係 reduced-grid patchify 排列（唔用作計算）。`vrows` rms 1.4468、absmax 7.07。
- **溢出檢查**：eps0 1.375 唔係飽和上限（√2≈1.414 係兩等能量場的上限；再大只會更大）；在此量級，8-step relL2 1.1118 已經係「飽和後」——8-step 的 relL2 唔再係 ε₀ × G 的線性放大（implied G 0.81），而係 chaotic divergence 後的 final decorrelation。

### 3.5 與 NIMNIM 閘值對照（`p92_ab1_metrics.json` → `nimnim_thresholds`）

| 閘值帶 | 條件 | 本量測 | 判定 |
|---|---|---|---|
| ε₀≤0.05 | locally decent → compounding／residual 分支 | ε₀＝**1.375** | ✗ |
| 0.05<ε₀≤0.15 | gray：band split 決定 | — | ✗ |
| **ε₀>0.15** | per-step approximation 已超出可達預算 → **record floor，close M3.1**（speed 機制仍成立） | **1.375（>0.15 約 9×）** | **✓ 命中** |
| band split（gray 用） | low-band≤0.05 且 hf dominant → COMP+step0 或可 perceptual；low-band>0.10 → fundamental | **low-band 1.3597（>0.10）、hf 1.1925** | **fundamental**（low-band 誤差係主因：ε² 88.7 %；hf 亦唔細且反相關） |

- **解讀**：2/3 grid 的 1-step velocity 同 full-res velocity 幾乎反相關（cos −0.53、relL2 1.38）——唔係「低頻正確、只失高頻」（若係咁，low-band relL2 應該細、hf 大）。**低頻誤差已經與 hf 誤差同量級（1.36 vs 1.19）且方向相反** → 唔係 bilinear 低通＋context loss 的小偏差，而係 **reduced-grid forward 本身教出的 velocity 方向已經不同**（OOD patch statistics＋63 % context loss＋fractional positions（F3–F5）＋混沌動力），**喺 step 0 已完全偏離**。因此：
  - COMP λ 只補 blind-band（hf）→ **唔可能修 low-band**（COMP null-space 性質 t5；且 hf 本身都反相關 → λ 補只會更差）；
  - 「step0-only」在 8-step 亦只係把 1 個反相關 velocity 注入，後果只會稍少（p91 已證 2 步後饱和）；
  - **relL2 2e-2 gate 完全不可達**（ε₀ 需 ≤0.004–0.008；實測 1.375——差 2 個數量級）；
  - **perceptual-only 亦要留意**：low-band 方向錯代表構圖／運動方向會變（8-step p91 video cos 0.31 已示）；唔係「只係少 hf detail」的 perceptual 等級差。
- **speed 機制**：8-step DiT 182.264 s vs p90 218.970（−36.71 s／−16.8 %），spectral step forward 7,698.7 ms vs full 25,117.6（本 run 亦係 7.7 vs 25.1 s；attn 0.23×）——**速度獲益係真實且符合模型預測（within 1 %）**；只有 quality 唔過。
- **8-step 反推一致性**：p91 的 8-step final video relL2 1.1118（cos 0.31）——若 1-step 已 cos −0.53，兩步 spectral 後持續發散到 cos 0.31（另一方向）係 coherent：兩個 spectral step 的 velocity 都會拉向錯誤方向，step 2 起 full-res 又被已偏離的 x 帶住。

### 3.6 資源／健康（monitor）

| | A（off） | B（on） |
|---|---|---|
| monitor samples | 17 xpu-smi／20 host | 9／11 |
| VRAM peak MiB（top3） | **23,779**（23,593／23,593／23,779）、avg 18,798.1 | **22,983**（22,983×3）、avg 14,210.7 |
| host avail min／max MiB | 27,871／29,335 | 28,158／29,268 |
| power peak／avg W | 396／271.2 | 370／174.6 |
| temp core／mem peak °C | 62／62 | 57／56 |
| util peak／avg % | 100／77.9 | 100／57.8 |

- 兩者 VRAM **<28 GiB ✓**（餘 ~3.2 GiB／~4.1 GiB）、≤25.0 GiB ✓；host RAM headroom ≥27.8 GiB；單 process／queue／handle。
- Gates／health：baseline 23:24:48Z → after A 23:25:26Z → after B 23:26:05Z（見 §0 表）；**RESET 0→0、OOPS 0→0、OOM 0→0、ZOMBIES 0→0、healthy 3→3**。
- 收尾（23:28:49Z）：resets 0／oops 0／oom 0／zombies 0／healthy 3／util 0／58 W／42/42 °C／GPU idle 228 MiB／avail 29,360 MiB／nodata 1／leftover 0／uptime 18:34（連續、冇 reboot）。
- **0 事故（冇 segfault／timeout／reset 0→1／Oops／OOM／SSH hang／NaN）；0 retry；2 gated GPU runs；timeout 600 s INT＋45 s grace 未觸發。**

---

## 4. 限制／備註

- **A run 的 `GATE: FAIL` 只是 1-step vs 8-step anchor 的 sha parity gate**（p91 script 的 off 規則；1-step 必然唔同）。健康 gate（resets／Oops／OOM／zombies／healthy／finite／log）全部 PASS；rc_dit=0；**唔係 crash／timeout／reset**。已記錄；Phase 93 建議把 off parity gate 限制在 `steps==8`。
- **p92 加的 dump instrumentation**：全部 env-gated（`P11_SPECTRAL_DUMP` 非空才寫）、default off；selftest 證 dump-on 輸出與 dump-off **bit-equal**、dump-off 兩次 run bit-equal；off path 其它部分未改（`model_step` 只加 `si` 參數＋dump block）。小檔案（14 MB／f32 tensor）；dump 寫喺 host 端（torch→numpy→tofile，CPU），GPU 上冇新 kernel。
- **NIMNIM patch 的 `vrows_low_s<i>` dump bug**（`astype`）：只在 dump 開啟時觸發，會令 fail-closed fallback 靜默吃掉 spectral step（log 會有 `spectral step failed`）；p92 已修（`p92_fix1_and_dump_p11run.diff` 一部分）；已回報在結果內（未通知 NIMNIM bot；原檔未改）。
- **只係 n=1 的 1-step A/B**：ε₀ 1.375 的數量級差距（vs 閘值 0.15）遠大於 run-to-run 噪音（±0.3 s timing；descriptor 的 seed 固定所以 numeric 可重現）；冇跑 optional B2（COMP λ sweep）——因為 ε₀ 落 >0.15 帶、low-band>0.10 fundamental，COMP 唔改 verdict。
- **未跑 8-step／speed／VAE／perceptual**（依 task）；**P11_SPECTRAL default 仍 off**；**未改 owner／系統／容器**；**未 commit**。
- 保留：`/tmp/xuan-xpu-p92`（1.7 GB；含 `runs/spectral_ab1_{off,on_fix1}/{dump,out}`、`runs/p92_ab1_metrics.json`、`sanity*.py`、`p92_*.out`）；`/tmp/xuan-xpu-p91`／`p90`／`p89`／`p88`／`p82`／`p75` 原樣未改。
- samples 只放 logs／timings／gate／metrics／dump 分析（**唔放 dump 大檔／latents.pt**）；冇傳私密資料。

---

## 5. 下一步建議（Phase 93／owner 決定）

1. **依 NIMNIM 閘值：record the floor，close M3.1（quality 路線）**——ε₀ 1.375（>0.15）、low-band 1.360（>0.10）、hf 1.193：per-step approximation 本身已偏離，任何 8-step 變體（step0／COMP／DOWN=area／speed）都唔會回到 relL2 2e-2；**M3.1 spectral 只保留為 opt-in／perceptual-only 的候選**（在 owner 決定 quality policy 前，default 保持 off）。
2. **若 owner 仍要速度**：
   - 要 **owner 明確接受 perceptual-only gate**：下一步需 VAE decode＋PSNR/SSIM/LPIPS/frame-stat/previews（1 次 `--stage vae`、單 process、VRAM<28 GiB）＋ **owner 可見的決定**；注意 low-band 方向已變（構圖／運動方向），perceptual 可能都過唔到。
   - 否則：**M3.2 Block Cache**（重用 KV/block，唔改 token 數→唔引入 OOD）／**M2 xuan-serve／TE cache**（砍 load／TE）／**M4 XeTLA／ESIMD XMX**（取代 closed sidecar；最長但最大）。
   - 由 50-block kernel 優化（attn 16.9 s／step 佔 67 %）取速度，而唔係 spectral 減 token。
3. **程式維護**：p92 tree 的 `p92_run_ab1.sh` 的 off parity gate 建議改為 `steps==8` 才檢查；NIMNIM 的 `vrows_low_s<i>` astype bug 已由 p92 diff 修正（可上游回 NIMNIM）；`P11_SPECTRAL=step0`／`COMP`／`DOWN=area` 已可用但未跑（Phase 93 若 owner 要 perceptual 候選才跑）。
4. **Ownership／decision**：M3.1 是否 close、是否接受 perceptual-only／opt-in 的 spectral、M3.2 是否開做——全部待 owner。

---

## 6. 交付物（未 commit）

- `XPU_PORT_PHASE92.md`（本檔）；`xpu/phase92/patches/{p11_spectral_p91fix_p11run.patch, test_spectral_p91_py.py, p92_fix1_and_dump_p11run.diff, p11_run.p92.py.final, p92_selftest_runner.py, p92_run_ab1.sh, p92_ab1_metrics.py}`。
- `samples/p92_spectral_diag/runs/{p92_ab1_metrics.json, p92_ab1_sanity.out, p92_final_health.txt, sanity.py, sanity2.py, sanity3.py, sanity4.py, spectral_ab1_off/{gate.log, env_snapshot.txt, rc_dit.txt, wall_dit.txt, latents_sha256.txt, run_dit.log, mon_summary.json, mon.log, host_mem.log, out/timings_dit.json}, spectral_ab1_on_fix1/{同上}}`；`samples/p92_spectral_diag/hosttests/{p92_test_spectral_p91_py.out, p92_test_spectral_host_py.out, p92_selftest_runner.out, p92_p91_selftest_runner.out, p91_selftest_runner.py}`。
- B70：`/tmp/xuan-xpu-p92`（保留；含 `work/xpu/phase11/{p11_run.py(dafb1dc8…), p91_runner.before_fix1, p11_run.py.p90.orig}`、`build/libp10dit.so` 7451dda5…、`runs/spectral_ab1_{off,on_fix1}/{dump,out}`、`runs/p92_ab1_metrics.json`、`p92_*.out`、`sanity*.py`、`p92_run_ab1.sh`、`p92_selftest_runner.py`、`p92_ab1_metrics.py`、`p92_fix1_and_dump_p11run.diff`、`p11_spectral_p91fix_p11run.patch`、`test_spectral_p91_py.py`、`p91_runner.before_fix1`）；`/tmp/xuan-xpu-p91`／`p90`／`p89`／`p88`／`p82`／`p75` 原樣；**未 commit、未改 owner／系統／容器、B70 開機 healthy（resets 0／Oops 0／healthy 3／GPU idle 228 MiB／uptime 18:34）**。
