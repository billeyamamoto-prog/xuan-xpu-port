# xuan-XPU：MiniMax-H3 的 Intel Arc Pro B70（XPU）移植與 tela 式優化

這個 repository 是將 [xuan](https://github.com/yixuzang01-design/xuan)（原生 C++20 / HIP MiniMax-H3 引擎）移植到 **Intel XPU（Intel Arc Pro B70 32GB）** 的工作成果與完整階段紀錄，目標是在 B70 上做類似 tela 的推論優化，並與官方 [intel/llm-scaler `omni`](https://github.com/intel/llm-scaler/tree/main/omni) XPU stack 比較效能。

> 原始上游專案的 README 保留在 [`README_UPSTREAM.md`](./README_UPSTREAM.md)。本目錄中的改動與報告以 Apache-2.0 相容方式衍生自上游 xuan；模型權重不包含在本 repo 中。

## 參考來源 / References

- **原始引擎（upstream）**：<https://github.com/yixuzang01-design/xuan>
- **效能比較目標（official XPU stack）**：<https://github.com/intel/llm-scaler/tree/main/omni>
- **技術 Roadmap（來自雲端模型建議）**：[`ROADMAP.md`](./ROADMAP.md)
- **本移植的階段報告**：`XPU_PORT_PHASE*.md`、`XPU_PORT_POC.md`
- **各階段程式碼 / patch / work tree**：`xpu/phase*/`
- **實驗紀錄、golden 對照與樣本**：`samples/`（大型 `.npy`／`.bf16` 陣列未納入 git，詳見 [`samples/README.md`](./samples/README.md)）

## 硬體與軟體環境

- GPU：Intel Arc Pro B70 32GB（XPU；`local_mem_size=131,072 B`、max work-group 1024、XMX INT8→INT32 / BF16 16×16×16）
- 工具鏈：Intel oneAPI 2026.2.1（icpx / SYCL）、oneDNN 2026.1.1
- 模型：Comfy-Org MiniMax-H3 系列（DiT `minimax_h3_ref2va_pruned_int8_convrot`、video VAE INT8 ConvRot、text encoder、audio VAE 等）
- 執行環境：Ubuntu / B70，owner 的 ComfyUI / model / venv 保持唯讀；新工具與建置放在 `/tmp`
- 安全限制：保持 B70 開機、單 process / 單 queue / 單 handle、VRAM < 28 GiB、單一 kernel launch ≤ 98,304 work-items、SLM ≤ 131,072 B、device pointer only、event chain、fail-closed；遇 segfault / timeout / engine reset / Oops / OOM / zombie / SSH 無反應立即停手，不重試、不自行 reboot/poweroff。

## 目前已完成（截至 2026-12-25，Phase 92）

- **完整 XPU 移植**：xuan 的 MiniMax-H3 流程（DiT、text refiner、video/audio VAE、tokenizer、mux 等）已移植並在 B70 上跑通；相關 API / ABI 修復、精確 rounding、記憶體與 SLM 限制對齊都記錄在各 Phase 報告與 `xpu/phase*/patches/`。
- **品質 parity（video gold parity MET）**：
  - video pixels relL2 **0.0387**（cos 0.9994）、velocity relL2 0.0347、final latent relL2 0.0351（Phase 50/51）
  - audio PCM relL2 0.6688、velocity 0.7648、final latent 0.5430；audio 主要是 bf16 精度鏈的混沌放大，不是功能錯誤（Phase 50/51 已記錄）
- **目前最佳已驗證速度**（Phase 75；1344×768、124 frame、res_multistep 8 steps、seed 4242、`P10_VSCALE=2^-12`、`--stage dit`，僅 DiT stage）：
  - `P11_ATTN_MICRO=0`（old）：**26,069.7 ms/step**，DiT wall **221.0 s**
  - `P11_ATTN_MICRO=3`（micro + chunk 16384）：**25,068.9 ms/step**（**−1,000.8 ms/step、−3.84%**），DiT wall **213.0 s**
  - 兩者 `final_latents.pt` **byte-identical**（sha256 `a211c114…`；video/audio relL2 0、cos 1.0）
  - 8-step 下節省穩定（每 step −0.97 到 −1.05 s）；VRAM peak old **24,318 MiB** vs micro3 **26,022 MiB**（<28 GiB，但只剩約 2 GiB 餘量）；host avail min 約 27.3 GiB；power peak 401/403 W；core temp 69/70°C；resets 0→0、無事故。
  - 目前 `P11_ATTN_MICRO` default 仍為 **0**（micro=3 未改預設，等待 owner/coordinator 決定）。
- **與官方 omni 的差距**（Phase 52/74/75）：
  - omni 官方 image（`llm-scaler-omni:0.2.0-b3-comfyui-bmg`）cold first job 267.57 s，8-step progress bar 約 **23.0–23.6 s/step**。
  - 我們 Phase 75：old 慢約 **+13.1%**、micro=3 慢約 **+8.78%**（若以 23.045 s/step 計）；Phase 52 舊全流程 warm port 總計 292.65 s（DiT 223.61 s + VAE 69.05 s）vs omni cold 267.57 s。
  - **尚未反超 omni**；目前主要剩下 attention sidecar 封閉二進位與 fused KV/MLP 尚未完成/未證明 full p10 效能。
- **Fused KV/MLP 研究進度**（Phase 62–79；獨立 mini harness 與 p10 整合）：
  - 已用 oneDNN XMX INT8 GEMM（`xpu_i8_gemm_bf16/f32`）取代 scalar dot，並保留 row-tiling / fast epilogue / compact prologue / WG-parallel / GEMM warm-up；mini harness parity 與 B70 安全驗證完整。
  - Phase 72/73 發現 **cold vs warm**：first-launch cold 成本佔 KV 97.5%、MLP 99.3%；warm steady-state 下 WG-parallel 比 serial 快 **4.56×**（KV 6.72 vs 11.61 ms、MLP 2.49 vs 30.37 ms、合計 9.21 vs 41.98 ms @R64）。
  - 但接上真正 p10 forward 後發現 fused module 的 ConvRot 原本是 **radix-2**，而 p10 validated dense ESIMD prologue 是 **radix-4 Kronecker H4^d**；現已修正為 radix-4 + 內層 m-loop（CPU parity 對 ESIMD = 0.0）並對齊 bf16 intermediate rounding。
  - Phase 78 tiny parity gate：KV v **2.069e-4 PASS**、MLP delta **6.30e-4 PASS**（Option A `P10_FUSED_FC1_F32=0` → bf16 fc1）、KV k **3.451e-3 FAIL**（gate 要求 ≤3.0e-3）。
  - **Phase 79（最新）**：修正 RNE `bf16_round` 與 SYCL `bfloat16` operand float-cast 後，tiny parity gate **PASS**：KV k **1.071776e-3**、v **2.069456e-4**、MLP delta **2.842292e-4**；**50 layers 全 PASS、zero fail-closed**，resets 0→0，VRAM peak 21,019 MiB。
  - **但 Phase 79 conditional 1-step fused-on cell（fused KV+MLP on）出現異常**：harness gate rc=0/resets 0→0，但 forward **192,265.4 ms** vs old **26,069.7 ms**（**7.4× slower**；kv 131,685.9 / mlp 42,076.4 / attn 16,149.0 ms），且 video latents **non-finite**（524,352 / 3,584,256 個 NaN；audio finite 但 relL2 4.06 vs anchor）。已停手：沒有 8-step / R=8192 / retry；fused toggles 保持 default off；待 Phase 80 診斷 full-shape fused NaN 與 `rt=32` weight-reread slowdown。
- **Phase 80（Roadmap M1.2 結果）**：找到 Phase 79 video NaN 根因並修正（`w.delta + r0*HIDDEN` chunk 邊界 OOB，只改 fused_mlp 分支；patch `p80_p10_long_dit_mlp_delta_fix.patch`）。MLP-only full p10 1-step（KV=0）GATE PASS、latents 全 finite（video 0 NaN；vs old video relL2 1.51e-2/cos 0.99992、audio 2.57e-2），但 MLP **44.14 s vs dense 3.43 s（12.86× 慢）**：P68PROF 證實 `rt=64` 行瓦片每層重讀 148 GB 權重（7,398.8 GB/forward），oneDNN cache 只有 2 miss；依 Roadmap M1.2 止損線（需 ≥1.2 s/step 節省）**結案，不收割**；fused toggles 保持 default 0。若要做 MLP 加速，需改為 large M=8192 GEMM + fused epilogue，不再用 rt=64/32 行瓦片。
- **Phase 81（Roadmap M1.3 結果）**：NIMNIM `P11_ATTN_MICRO_ALIAS`/chunk patch 原樣 apply、build rc=0、host mirror 8/8 PASS；B70 B1 1-step（micro0 / micro1+alias / micro3+alias）全 bit-identical（sha256 相同）：VRAM 峰值 23,795 / 24,094 / 25,145 MiB；B2 8-step micro1+alias GATE PASS、L2 bit-identical（sha256 `a211c114…`）、forward avg **25,165.5 ms/step（−904.2 ms/step、−3.47%）**、VRAM peak **24,491 MiB（≤25.0 GiB ✓）**、host avail min 27,298 MiB、power 403 W、core 69°C；resets 0→0、0 事故、0 retry。p75 文件 VRAM 舊值 24,318/26,022 是 current 單點；Phase 81 以 mon_summary max 重算為 **24,507/26,295 MiB**。建議正式 default 用 `P11_ATTN_MICRO=1`（8-step；micro3+alias 之 8-step B3 與 chunk=8192 待測）。
- **Phase 82（Roadmap M1.3 預設化）**：p10 預設正式改為 `P11_ATTN_MICRO=1`（`kMicroDefault=1`，alias default1；env 0/1/2/3 與 CHUNK/ALIAS override 不變），`libp10dit.so` build rc=0（md5 `7451dda5…`）。Run1（完全不設 env，8-step）GATE PASS、rc=0、wall 214.41s、forward avg **25,137.2 ms/step（−932.5 ms/step、−3.58% vs old 26,069.7）**、ws 2,808.2 MiB、VRAM peak **24,491 MiB（≤25.0 GiB ✓）**、latents sha256 `a211c114…` bit-identical。Run2（B3 micro3 + chunk8192，8-step）GATE PASS、wall 214.73s、25,177.2 ms/step（+40 ms 噪音）、VRAM 24,491 MiB、同 sha256。resets 0→0、0 事故、0 retry。目前 default 已切 micro1；micro3+chunk16384 的 8-step VRAM（預期 ~25.6 GiB）未驗，micro3 目前無證實速度好處。
- **Phase 83（Roadmap M1.4 VAE baseline）**：p83 tree 用 p11_run.py `--stage vae`（vendored ComfyUI VAE）跑唯一一次 gated 124f/1344×768 baseline：rc=0、wall **70.968 s**、video decode **55.526 s**、audio 1.833 s、mux 1.747 s、timings total 69.624 s、VRAM peak 6,296 MiB、host avail min 24,796 MiB、power 253 W、core 57°C/mem 66°C、resets 0→0、healthy 3。10.09s gap 重現為 **10.518 s**（loads 0.526 + stage wall−timings 1.343；最大候選為 p11_run.py 的 frames→uint8→np.save(384MB)→previews 段，Phase 84 需內部計時確認）。`R9700_VAE_PROFILE` 只在 xuan HIP VAE lib，不在 vendor ComfyUI path；外鄉人 M1.4 C++ patch（conv3d any/tile env）與此路徑未整合，需 Phase 84 profiling 後再判斷。
- **Phase 84（Roadmap M1.4 VAE inner profiling）**：p84 tree 加 env-gated profiling（`P84_VAE_PROFILE=1` default off，p11_run copy + byte-identical read-only vendor ComfyUI snapshot），唯一一次 gated run：rc=0、wall **68.860 s**、video decode 55.417 s、audio 1.816 s、mux 1.701 s、timings total 67.579 s、VRAM peak 6,296 MiB、resets 0→0。**gap 8.452 s 分解**：`np.save(frames_uint8.npy,384MB)` **4.761 s**、comfy import 1.830 s、previews 5 PNG 1.089 s、frames→uint8→CPU 0.377 s、residual 0.395 s；decode 係 device-bound（tiled_decode CPU enqueue 4.146 s = 7.5%）。輸出與 Phase 83 byte-identical（mp4 `3a4c13da…`、wav `d5bb3569…`、frames `75ce3e6a…`）。NIMNIM 分析：ROII 最高係 async artifact writes（−1.5–4s）、audio-thread overlap（−1.8–2.2s）、SDPA backend fix（−5–15s conditional）；weight-resident/tile 放大已否決。
- **Phase 85（Roadmap M1.4 host-side VAE overlap）**：套用 NIMNIM `p11_vae_stage_p84.patch`（ASYNC_IO/AUDIO_THREAD；default off）後 B1 GATE PASS、rc=0、wall **65.747 s**（p84 68.860，−3.11 s）、total_s 62.208 s（−5.37 s）、gap **8.452→3.027 s**（comfy import 2.32 + uint8 0.385 + av 0.026 + residual 0.297；np_save 4.787 與 previews 1.086 已進 artifact thread、audio 1.962 在 audio thread）、decode 55.415 s 不變、VRAM 6,296 MiB、resets 0→0；mp4/wav/frames/5 previews **byte-identical** 於 p83/p84 anchors。B2 SDPA probe：XPU default SDPA 已係 fused micro_sdpa，attention 約 366.5ms/chunk（~4.6% decode）；FLASH 上限僅快 ~1.0s、EFFICIENT 在 XPU fallback math 慢 9×、MATH 6.378ms → SDPA backend 選項否決、toggle 保持 off。**Roadmap M1.4 需 re-scope**：decode 55.4 s 為 GPU-bound floor，host overlap 只到 65.7 s；尚需 decode 內部 GPU-bound 分析與 streaming mux/weight-dequant cache 才能更接近 ≤48–54 s。
- **Phase 86（Roadmap M1.4 decode 內部 profiling）**：p86 env-gated decode-internal profiler（`P86_VAE_DECODE_PROF=1` default off；33 spans/17 op hooks/75 module hooks；vendor snapshot byte-identical）唯一一次 gated run：rc=0、wall **65.372 s**、total 61.613 s、decode **55.407 s**、mux 1.585 s、gap 2.569 s、VRAM 6,329 MiB、resets 0→0；輸出全部 byte-identical。**decode 內部**：CPU enqueue 只 **4,175.4 ms（7.54%）**，其餘 **51,231.5 ms（92.46%）係 device-async（GPU-bound）**；enqueue 內 int8 linear `op.linear_input_act` 3,112.5 ms/8,064 calls（`quantize_int8_rowwise` 1,007.3 最大、`int8_matmul_accumulate` 482.2、`rotate_activation` 322.1、`apply_input_act` 207.8、residual 42.1、`build_hadamard` 14.2、weight-copy eager body ~799.9）；attention enqueue 143.1 ms（SDPA ~4.6%）；`rms_rope` 537.0、`ff_forward` 1,471.4、`load_models_gpu` 408.0；196 tiles。XPU 冇 weight dequant（eager backend），所以 weight-dequant-cache 不適用。**誠實 re-scope**：decode 55.4 s 係 GPU-bound floor，M1.4 ≤48–54 s 無安全 lever；建議 re-scope VAE stage ≤57–58 s（除非 Phase 87 投資 streaming mux −2–3 s wall、vendor-side weight-copy cache ~0.8 s enqueue、torch.compile/Inductor eager int8 path）。
- **Phase 87（Roadmap M1.4 streaming chunked mux 首次驗證）**：NIMNIM vendor hook + runner streaming patch 已 clean apply、static/guard PASS；單次 gated run rc=0、gate PASS、resets 0→0、healthy 3，但 **streaming consumer 收到零 chunks → 600s timeout → fail-closed legacy re-mux**：wall 610.054s、decode 55.436s（不變）、mux 1.621s；輸出 mp4/wav/frames/previews 全部 byte-identical anchors。根因是 NIMNIM runner patch 的 P87.1：`_on_chunk = None` 未綁定到 `_on_chunk_finalize`，vendor hook 收到 None 不觸發；one-line fix 已在 `xpu/phase87/patches/p87_p11_stream_mux_patcher.py`，Phase 88 將套用後再做一次 gated streaming run。
- **Phase 88（Roadmap M1.4 streaming chunked mux 成功）**：套用 P87.1 one-line fix 後 streaming mux 第一次成功（`enabled:true, fell_back:false, frames:124`）：**wall 61.646 s**（p86 65.372，**−3.726 s**）、total 60.345 s（−1.268 s）、decode 55.467 s、consumer 57.920 s 與 decode 重疊、t_uint8_d2h 0.173 s、t_mux 0.045 s；VRAM peak 6,329 MiB、host avail min 24,731 MiB、power 251 W、56/64°C；resets 0→0、healthy 3、0 事故；mp4 `3a4c13da…`／wav `d5bb3569…`／frames `75ce3e6a…`／5 previews **全部 byte-identical anchors（streaming-path mp4，非 fallback）**。Roadmap M1.4 目前 re-scope 為 VAE stage total 60.345 s／wall 61.646 s；仍需 default 切換/組合矩陣驗證才能預設開啟 streaming mux（目前需 env `P11_VAE_STREAM_MUX=1` 等）。
- **Phase 89（Roadmap M1.4 預設化）**：`P11_VAE_STREAM_MUX`／`P11_VAE_ASYNC_IO`／`P11_VAE_AUDIO_THREAD` 的 unset default 改成 ON（env `=0` 可關閉；`P11_VAE_TIMERS` default OFF）；不設任何 `P11_VAE_*` env 的 gated default run：rc=0、streaming enabled/fell_back false/frames124、wall **61.710 s**、total **60.405 s**、decode 55.465 s、mux_s 57.8674（consumer 重疊）、VRAM 6,296 MiB、host avail min 24,945 MiB、power 251 W、56/64°C、resets 0→0、healthy 3；輸出全部 byte-identical anchors。備註：p89 gate 腳本曾因 TIMERS default OFF 誤印 GATE FAIL（run/invariants 正常，已修正腳本但未重跑）；legacy `STREAM_MUX=0`/combo/fail-closed trip test 未重驗。Roadmap M1.4 目前 VAE stage total 60.405 s／wall 61.710 s。
- **Phase 90（目前最佳預設 E2E 實測）**：同一 session gated 序列（TE cache hit → DiT 8-step default micro1 → VAE default streaming/async/audio）：rc=0、GATE PASS、resets 0→0、healthy 3、0 事故；**DiT wall 218.970 s**（load 13.345／refiner 0.722／sampler 203.878；forward avg 25,120.4 ms/step）、**VAE wall 61.993 s**（total 60.616／decode 55.415／mux_s 57.90）→ **E2E 總 wall 280.963 s**（TE cache hit 未計 wall）；VRAM peak 24,491 MiB、host avail min 24,718 MiB、power 400 W、68/76°C；輸出全部 byte-identical anchors（latents `a211c114…`、mp4 `3a4c13da…`、wav `d5bb3569…`、frames `75ce3e6a…`）。**目前仍比 omni cold 267.57s 慢 13.39s（+5.0%）；Roadmap M1 ≤245s 差 35.96s（+14.7%）**。若加 TE cold 28.5s 估算 port cold≈309.5s。
- **Phase 91（Roadmap M3.1 Spectral Tracing 首次 B70 測試）**：spectral patch reconcile 到 p90 tree（p11_run.py md5 4f4c518a；off default inert；fail-closed）guard PASS；唯一一次 gated `P11_SPECTRAL=on` 8-step DiT run：rc=0、GATE PASS、resets 0→0、healthy 3；**DiT wall 182.264 s（vs p90 218.970，−36.7 s）**，spectral-step forward 7,672/7,491 ms；VRAM 25,150 MiB、host avail min 27,664 MiB、399 W、68/74°C。**但 quality gate FAIL**：video latents vs p90 anchor relL2 **1.1118**（cos 0.3099）；audio 非 bit-identical（relL2 0.694）即使 audio path 未改。CPU host-tensor probes 排除 lib-state reset damage、S-prime tables、spectral I/O/audio detach、input reshape；最可能係 2/3-grid OOD approximation 本身（未直接證明）。未跑 speed；Phase 92 需要 1-step velocity A/B diagnosis 與 fallback（0.5× grid/step-0 only/video-only）。
- **Phase 92（Roadmap M3.1 Spectral floor 確認）**：FIX-1（audio RoPE anchors 釘回 full-grid）clean 套用、host suites 全 PASS（NIMNIM 8/8、舊 13/13、p91 selftest、SELFTEST-P92）；P11_SPECTRAL default off／off path byte-identical。Stage A 1-step gated A/B：forward 25,117.6→7,698.7 ms；**ε₀=relL2(mv_low,mv_full)=1.3754（cos −0.534）、low-band 1.360、hf 1.193、audio velocity relL2 0.170（cos 0.988）**；依 NIMNIM 閾值（ε₀>0.15、low-band>0.10）記錄 floor，**關閉 M3.1**（speed 機制 −36.7s 仍成立但品質不可用）；未跑 8-step/speed/VAE/perceptual；resets 0→0、healthy 3、0 事故。
- **其他**：聲學/影像 VAE、LoRA、checkpoint loader、Stage C/E、model-compat 等子模組已有 compile/host tests 與 Phase 報告；部分仍待 B70 GPU parity（見各 Phase 報告）。

## 目前遇到的主要問題（需要雲端強模型指路）

1. **如何關閉與 omni 約 8.8% 的 per-step 差距（目前 25.07 vs 23.0–23.6 s/step）？**
   - 我們的 attention 仍用 validated old sidecar（約 16.8 s/step）；之前嘗試 flash 重寫在 B70 上慢 14.9×（memory-bound），已擱置。`P11_ATTN_MICRO=3` 的純 copy scatter kernels 只能省約 1.0 s/step，剩下的 softmax/score 運算在封閉的 sidecar binary 內。
   - 是否有其他可以在不改 sidecar 內部的情況下，從 attention 調度、K/V layout、chunk 排程、L2 重用或呼叫介面拿到更多？還是應該投放時間在 fused KV/MLP 或 VAE/其他 stage？

2. **Fused-on 1-step full-shape 為何出現 NaN 與 7.4× 慢？該如何診斷？**
   - tiny-shape parity 已 PASS：KV k 1.071776e-3、v 2.069456e-4、MLP delta 2.842292e-4，50 layers PASS、zero fail-closed；但 full-shape 1-step fused-on cell 卻出現 forward 192,265.4 ms（old 26,069.7 ms；kv 131,685.9 / mlp 42,076.4 ms）與 video latents 524,352/3,584,256 NaN。
   - 懷疑方向：(a) tiny-shape gate 未覆蓋 full sequence/`rt=32` 路徑的 buffer/offset/stage 邊界或 NaN 傳播；(b) fused full-shape 的 `rt=32` weight-reread / stage call overhead；(c) fused 與 p10 block 介面/同步/scratch 邊界在真實 shape 才出現。
   - 想請教：應該用什麼 device dump / 分段檢查 / 小型 shape 擴張策略來定位 first NaN 與重量讀取成本？是否應先退回 p10 dense path（或 mixed path）而停止 full fused？

3. **Fused KV/MLP 能否在 p10 full sequence 上真正快過 dense？**
   - mini harness warm 數字好（KV 6.72 ms / MLP 2.49 ms @R64），但 cold overhead 97–99%；p10 full shape 的實際效益未量測。
   - 目前 p10 已 wire 好 `P10_USE_FUSED_KV` / `P10_USE_FUSED_MLP`（default 0；off 時與 validated dense path bit-identical），但 fused-on tiny gate 仍未全過。
   - 請教：若 gate 通過，應如何設計 full p10 A/B 與 R=8192 end-to-end 量測？是否應先做 mixed path（只 fuse 部分）或先優化 dense KV/MLP？

4. **`P11_ATTN_MICRO=3` 是否應改為預設？**
   - 它 bit-identical、可省約 1.0 s/step，但 VRAM peak 由 24,318 升到 26,022 MiB（<28 GiB，只剩約 2 GiB 餘量）。
   - 想請教：在 32GB B70 的 VRAM 安全餘量下，是否建議開啟？有沒有方法降低 micro/chunk 的 VRAM 成本？

5. **VAE / 其他 stage 與 end-to-end 差距**
   - Phase 52 的 VAE stage（video decode 55.37 s、audio 1.78 s、mux 1.81 s）未在 Phase 75 重新量測；若 omni total 267.57 s、我們目前 end-to-end 仍較慢，除了 attention/KV/MLP 外，是否應優先處理 VAE decode 或其他 stage？
   - 如何在不破壞 parity 下優化 VAE decode / mux？

6. **Audio parity**
   - video gold parity 已通過；audio relL2 約 0.54 latent / 0.67 PCM，經分析是 bf16 精度鏈放大（非 bug）。若之後需要更佳 audio 品質，是否有建議的數值策略？

## 目錄結構

- `XPU_PORT_PHASE*.md`：Phase 1–78 的完整階段報告（每階段目標、實作、B70 結果、事故與限制）
- `xpu/phase*/patches/`：每階段的 patch / diff / README
- `xpu/phase*/work/`、`xpu/phase*/`：程式碼快照與相關工作檔案
- `samples/`：golden reference、parity logs、小型 JSON/MD 與各階段樣本；大型 `.npy`／`.bf16` 陣列未入 git（見 `samples/README.md`）
- `README_UPSTREAM.md`：原始 xuan 專案 README
- `LICENSE`：Apache-2.0（沿用上游）
- 原始 xuan 程式碼（CmakeLists、src 等）保留在本分支中，便於比對上游與重現

## 重要驗證與安全紀錄

- 目前 B70 reset baseline = 0（2026-12-25 由主人手動重開後）；後續 Phase 65–78 都維持 resets 0→0、Oops 0、OOM 0、zombies 0、owner containers healthy 3。
- 歷史上曾因 standalone probe 超過 98,304 work-items（1.38M WI）造成 kernel Oops / GPU 100% stuck / zombie，之後主人手動重開 B70；事件完整記錄在 `XPU_PORT_PHASE60.md`、`XPU_PORT_PHASE61.md` 與 `samples/p62_minharness/incident/`。
- 因此所有 kernel launch 都必須 ≤98,304 work-items，SLM ≤131,072 B，單一 process/queue/handle；任何事故立即停手。

## 想請雲端強模型協助的重點（摘要）

1. 剩餘 ~8.8% 效能差距：在 attention sidecar 封閉二進位限制下，下一步最值得投入哪個方向？fused KV/MLP、mixed path、VAE/其他 stage，還是 sidecar 外部重排？
2. Fused-on full-shape 1-step 的 NaN 與 7.4× 慢：診斷策略、是否值得繼續 full fused，或應退回 dense/mixed path。
3. fused KV/MLP 在 full p10 / R=8192 的效能驗證設計，以及是否值得繼續。
4. `P11_ATTN_MICRO=3` 預設化的 VRAM 風險與建議。
5. 如何在 32GB B70 與 31GB host RAM 的安全限制下，達成更接近甚至反超 omni 的 per-step / end-to-end 速度。

---

*本 repo 為研究/移植紀錄，所有數字皆來自 B70 實測或各 Phase 報告；若需重現某一 Phase 的結果，請先看該 Phase 報告的環境、toggles、timeout 與安全注意事項。*
