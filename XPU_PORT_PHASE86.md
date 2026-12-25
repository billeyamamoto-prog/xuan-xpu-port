# XPU 第八十六階段：Roadmap M1.4 — vendor ComfyUI VAE decode 內部 profiling（拆解 55.4 s GPU-bound）（item 360）

日期：2026-12-26（CST 03:38–03:56；UTC 19:38–19:56）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p86`（由 `/tmp/xuan-xpu-p85` 派生；**保留**）；`/tmp/xuan-xpu-p85`、`p84`、`p83`、`p82`、`p81`、`p75`… 保留未改 · bot-2／NIMNIM 原檔唯讀 · 未改 owner venv／`~/h3-intel`（vendor 唯讀）／系統套件／模型／容器 · 未 reboot/poweroff · 未 commit · **冇傳私密資料**。
環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1、oneDNN 2026.1.1、owner venv torch 2.15.0+xpu、xpu-smi 2.2.0、uptime 14:54→14:56（連續、冇 reboot）。**pre-run baseline（19:48Z）：resets=0 / Oops=0 / OOM=0 / zombies=0 / healthy=3 / GPU idle 228 MiB / 59 W / temp 41/42 °C / host avail 28,999 MiB / xpu-smi ps nodata=1 / leftover p11_run=0。**

> **本階段一句話**：從 `/tmp/xuan-xpu-p85` 派生 `/tmp/xuan-xpu-p86`（p85 的 NIMNIM host toggles 原樣保留，p11_run.py md5 3b70db94… ＋ 3 個 default-OFF toggle 不變），再加 **env-gated decode-internal profiler**（`P86_VAE_DECODE_PROF=1`，default OFF：`p86_prof.py` no-op ＋ `p86_prof_impl.py` 33 個 span／17 個 op-hook／75 個 decoder module-hook；冇改 tensor/math/輸出；vendor snapshot 唯讀 copy md5 = owner 原值），B70 tree 的 `p11_run.py` md5 3b70db94… → **cc756276…**、AST/py_compile/owner-venv import OK、env unset 時 `PROF.enabled()==False`；**一次 gated run**（`p86_decode_profile_default_124f`，同 p82 default latents sha a211c114…、124f/1344×768、`--stage vae`、`P86_VAE_DECODE_PROF=1 P11_VAE_TIMERS=1 P11_VAE_ASYNC_IO=1 P11_VAE_AUDIO_THREAD=1`）：**rc=0、GATE PASS**、**wall 65.372 s**（p85 65.747；p84 68.860）、**total_s 61.613 s**、**decode 55.407 s**（p85 55.415、p84 55.417；不變）、mux 1.585、gap **2.569 s**；**輸出 mp4 3a4c13da…／wav d5bb3569…／frames 75ce3e6a…／5 previews 全部與 p83/p84/p85 anchors byte-identical**；VRAM peak 6,329 MiB、host avail min 24,610 MiB、power peak 254 W、core 56 °C／mem 64 °C、resets/Oops/OOM/zombies **0→0**、healthy 3→3、**0 事故、0 retry**。**decode 55.407 s 內部拆解**：`v.tiled_decode` CPU enqueue wall **4,175.4 ms（7.54 %）**；其餘 **51,231.5 ms（92.46 %）係 device-async queue wait**（同 p84 的 92.5 % 一致）。在 4,175 ms 的 enqueue 內：`vu.forward`（56 個 batched-4 group-forward）4,097.9 ms；`vu.block_forward` 3,864.4 ms（2,016 calls，1.917 ms/block）＝ `vu.attend` 1,681.5（`vu.rms_rope` 537.0 ＋ `vu.attention` 143.1 ＋ to_qkv 的 linear 約 1,001.4）＋ `vu.post_attention` 2,176.5（`vu.ff_forward` 1,471.4 ＋ to_out 的 linear ＋ norm2 摺入）；**int8 linear 路徑**（`op.linear_input_act` 3,112.5 ms／8,064 calls＝每 block 4 個 linear）＝ `op.tw8.linear_input_act` 2,897.5 → `op.ck.int8_linear` 2,875.7 → 其子項 `quantize_int8_rowwise` **1,007.3（最大單項）**＋`int8_matmul_accumulate` 482.2（actual GEMM）＋`rotate_activation` 322.1（convrot Hadamard）＋`apply_input_act` 207.8（rms_norm/swiglu 摺入）＋`apply_residual` 42.1＋`build_hadamard` 14.2（cached）＝ 2,075.8，**未計入的 799.9 ms＝ eager int8_linear 本體的 weight `.to().contiguous()`、weight.T.contiguous()、scale-back loop（float/cast/cat）、bias add**（即 **weight staging／cast 只在 eager 路徑，係 8064 calls 的重複 799.9 ms**）；`cast_bias_weight` 103.4 ms（12,096 calls，no-op 級）、`load_models_gpu` 408.0 ms（decode 開始的一次性 weight load，2 calls）、`build_hadamard` 14.2 ms（cache hit 之後幾乎免費）；**attention 本身（`vu.attention` 143.1 ms enqueue）只 0.26 % of decode；SDPA 只需 366.5 ms/chunk（Phase 85 B2）≈ 4.6 % decode**。**結論：decode 55.4 s 係 GPU-bound（92.46 %）；可省空間集中喺「device 工作」——int8 linear 的 per-call activation 量化＋rotation（1,007＋322 ms enqueue，device 上 elementwise 佔比待定）＋每-block 4 個 int8 linear 的 eager scale-back/bias；Python loop 只 7.5 %。Phase 87 建議：暫時唔好再砌 host-side；可行/不可行 lever 逐一排序（見 §6），Roadmap M1.4 誠實 re-scope：decode floor ~55.4 s，M1.4 ≤48–54 s 需要 decode device 工作 −7+ s（本階段找不到安全 lever → 建議 re-scope 目標至「VAE stage ≤ 57–58 s（decode 55.4＋gap ≲2.6）」）。**

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 360，Roadmap M1.4）** | (1) 準備 `/tmp/xuan-xpu-p86`＋ decode 內部 env-gated profiling instrumentation（default off；不改 p85/p84 tree、worktree/bot-2/NIMNIM 原檔、不 commit）；(2) **一次** gated decode-profile run（安全；timeout 900 s INT＋45 s grace；單 process/queue/handle；VRAM<28 GiB；host RAM headroom；監控/gate；無 retry、唔跑第二 shape/run）；(3) `XPU_PORT_PHASE86.md`＋`xpu/phase86/patches/`＋`samples/p86_vae_decode_profile/`。 |
| **p86 tree（B70 `/tmp/xuan-xpu-p86`，保留）** | 由 `/tmp/xuan-xpu-p85` `cp` 派生（`tar` 排除大型 `runs/`/`runs_p75_anchor/`/`dump_*/`/`build_baseline/`；13 MB）；**p85 tree 原樣未改**（`p11_run.py` md5 3b70db94…）；p86 內：`work/xpu/phase11/p11_run.py` md5 **cc7562769bfc878adcda66e7cfcd58f5**（instrumented copy；原檔 `p11_run.py.p86.orig` md5 **3b70db9420bedbac4c39e2bf6071e28a** = p85 patched 值）、`work/xpu/phase11/p86_prof.py` md5 **fca2a092d50e0c5e6265f3d9319022de**（no-op；`enabled()` 預設 False）、`work/xpu/phase11/p86_prof_impl.py` md5 **346f6290b0c699bcdbc846177e60ea45**（active profiler＋hooks）、`p86_patch_p11.py` md5 **5252b727fbd80067bdc4a4d863ab6bc2**（literal-replacement patcher；2 global＋6 run_vae_stage edits；`--check` clean）、`p86_p11_run_py.diff`（109 lines）、`p86_run_vae.sh` md5 **564f40cce5673e747268b32fc0d97b86**（gate 腳本；env snapshot 次序已修，exports 先於 snapshot）、`vendor_snapshot/ComfyUI/`（唯讀 tar copy；808 MB；`comfy/ldm/minimax/vae.py` md5 **46834758…**、`comfy/sd.py` **fb5879f9…**、`comfy/ops.py` **096aeace…** = owner 原值；owner 原檔冇改）、`runs/p82_default_res8/out/final_latents.pt`（sha a211c114… = anchor）。**冇 build**（純 Python runner；`build/libp10dit.so` md5 7451dda5… 不變、`--stage vae` 唔 load 佢）；**冇 p84 profiling hooks**（p85 tree 派生，`grep -c P84_VAE_PROFILE/p84_prof p11_run.py` = 0）。 |
| **profiling 方法（env-gated；default OFF）** | `P86_VAE_DECODE_PROF=1`（default unset → `p86_prof.enabled()==False`；只 import 一個 no-op module；validated path 不變，owner venv 已驗 `enabled(default)=False`、`enabled(env=1)=True`）。開啟時 p11_run 載入 `p86_prof_impl`（`P86_PROF_IMPL` 可覆寫）＋`Prof()`（per-span `perf_counter_ns`；O(1)/span；鎖只用於 events 不用於 per-call）。**A. vendor 結構**（`install_vendor_hooks`；monkey-patch 模組 class/module-level 函式）：`sd.VAE.decode`、`MiniMaxH3VideoVAE.decode/decode_temporal/tiled_decode/_adaptive_decode/_decode_pixels/_decode_tile_row/_finalize_pixels`、`unpatchify/create_token_ids`、`ViT3DDecoder.forward`、`TransformerBlock.forward/post_attention`、`Attention.attend/attention/rms_rope`、`FeedForward.forward`。**B. op-level**（`install_op_hooks`；17 個，全部已裝成功 — `installed.op` 17 項）：`comfy.ops.linear_input_act`、`comfy.ops.cast_bias_weight`、`comfy_kitchen.int8_linear`、eager 後端 `int8_linear/quantize_int8_rowwise/_int8_matmul_accumulate/_apply_residual/_apply_input_act/_rotate_activation/_build_hadamard`、`comfy_kitchen.tensor.int8_utils._rotate_activation`、`TensorWiseINT8Layout.linear_input_act`、`comfy.ldm.modules.attention.attention_pytorch`、`comfy.rmsnorm.rms_norm`、`comfy.model_management.load_models_gpu`、`comfy.quant_ops.ck.rms_rope_split_half_（`_` 與 non-`_`）`。**C. decoder module-level**（`install_decoder_op_hooks`；instance-level，video VAE only；75 個 modules）：`x_embedder`、`norm_out`、`proj_out`、每 block `norm1`/`norm2`。**D. plan recorder**（pure-Python、read-only vendor calls）：`plan_for_decode` → chunk/tile plan。**E. counters**：call counts + 最大 shape。**冇 torch.profiler（default）**（`P86_PROF_TORCH=1` 可選，本次 unset — Phase 85 B2 已證 profiler overhead ~28 %）；**冇 stream sync（`P86_PROF_SYNC` 本次 unset）** → 全部 span 係 **CPU-side enqueue wall**（同 p84 同一種量度；decode 整體係 wall 包含 async wait）。**唔影響輸出**：byte-identical。 |
| **Host preflight（CPU、冇 GPU）** | 3 個檔 `py_compile` OK、`ast.parse` OK、owner venv import OK（`enabled(default)=False`）、`install_vendor_hooks/install_op_hooks` 對 real vendor snapshot 成功（17 op-hooks installed；wrapped 檢查全 True）、`plan_for_decode` unit（stub VAE）→ pad_tokens 0 / num_chunks **7** / tiles_per_chunk **28** / tiles_total **196** / y_idx [0,160,336,512] / x_idx [0,176,352,528,704,896,1088]（同 Phase 83 一致）。**`p86_prof_impl` 的 max_shape/counter 比較 bug（`ex.get("last")` vs `"dim"`）已修**（`py_compile` OK）。**注意量度缺口（誠實記錄）**：`op.eager.int8_linear`（eager 包 module 的屬性）與 `op.ldm.attention_pytorch` 的 counter 在 run 中為 0 — 因為 vendor 端在 import 時以 `from ... import optimized_attention` 捕獲咗原函式、而 comfy_kitchen registry 係 by-module 取 `getattr(eager, "int8_linear")`（`eager` 係 package module，`__init__` 由 `.quantization` import 咗名字 → 我哋 wrap 的是 `quantization` 那個）；所以各自冇分開計到（見下：兩者都已被包圍的 `vu.attention`/子 op 覆蓋）。唔影響結論。 |
| **Run 1（唯一 gated GPU run）`p86_decode_profile_default_124f`** | `bash ./p86_run_vae.sh p86_decode_profile_default_124f 900`（script 內 export `P86_VAE_DECODE_PROF=1 P86_VENDOR=$R/vendor_snapshot/ComfyUI P11_VAE_TIMERS=1 P11_VAE_ASYNC_IO=1 P11_VAE_AUDIO_THREAD=1`；`PYTHONUNBUFFERED=1`；`timeout -k 45 --signal=INT 900`；單 process／queue／handle；before/after gate；no retry）；**rc=0、GATE PASS**（resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3）、**wall 65.3718 s**；timings_vae：video load 0.1718 / **video decode 55.4069** / mux 1.5848 / **total 61.6133**；`p84_segments`：t_load_latents 0.0091、t_comfy_import 1.8102（cumulative from t_total0）、t_video_load 0.1718、t_decode 55.4069、t_uint8_d2h 0.4139、t_audio_load 0.0739、t_audio_decode 1.8069、t_av_import 0.0455、t_mux 1.5848、t_np_save 4.8511、t_previews 1.0886。**VRAM peak 6,329 MiB**（avg 5,561.7；top3 6296/6296/6329）、**host avail min 24,610**（max 29,047）MiB、**power peak 254 W**（avg 211.3）、**core 56 °C／mem 64 °C**、util peak 100 %（avg 81.4 %）、mon×30 / host×34 samples；**0 事故、0 retry、1 gated run total**。 |
| **與 Phase 85／84／83 anchors 對照** | wall：p83 70.968 → p84 68.860 → p85 65.747 → **p86 65.372**（−0.375 vs p85，noise 級）；total：69.624 → 67.579 → 62.208 → **61.613**（−0.595）；**decode 55.526→55.417→55.415→55.407**（不變，profiling 唔改變 decode）；mux 1.747→1.701→1.632→**1.585**；**gap（total − decode − vload − mux − aload − adec）**：10.518 → 8.452 → 3.027 → **2.569**（p86：comfy import 1.810 ＋ uint8 0.414 ＋ av 0.046 ＋ residual 0.309 ≈ 2.569；p85 為 3.027：comfy import 2.319＋uint8 0.385＋av 0.026＋residual 0.297；差值係 comfy import 之 run-to-run 噪音 ±0.5 s）；**wall−total 3.759 s**（p85 3.539；= thread join 尾部 accounting，見 §3.4）。 |
| **輸出 parity（byte-level）** | mp4 **3a4c13dad9d8416860637d7f26287352b2ee2d1dddb29ee95303b06378f0f0e1**（= p83/p84/p85 anchor）、wav **d5bb3569…**、frames_uint8.npy **75ce3e6abce2…**、previews ×5 全部 **byte-identical**（2e372494…／e6eed331…／ec59a466…／5284dc11…／a0b78a1d…）→ **profiler 唔影響任何輸出位元**（same pixels → same frames → same gold parity relL2 0.0387／cos 0.9994）。 |
| **gates / health** | gate.log before（19:48Z: resets 0/oops 0/oom 0/zombies 0/healthy 3/avail 28,999/GPU util 0/58 W/41 °C/228 MiB/ps nodata=1/leftover 0）→ after（19:50:13Z: resets 0/oops 0/oom 0/zombies 0/healthy 3/avail 28,688/util 0/62 W/48 °C core、54 °C mem/415 MiB/leftover 0）→ `RESET 0→0 OOPS 0→0 OOM 0→0 ZOMBIES 0→0`；收尾（19:50:49Z：resets 0 / oops 0 / oom 0 / zombies 0 / healthy 3 / util 0 / 59 W / 43/48 °C / GPU 228 MiB idle / avail 29,017 MiB / leftover 0 / ps nodata=1）。**0 事故**。 |
| **結論 / 下一步（Phase 87）** | **decode 55.4 s = GPU-bound（92.46 % device-async；CPU enqueue 只 7.54 %）**。**enqueue 側（4.175 s）** 最大項：`vu.forward` 4.098 s → block 3.864 s → attention 1.681（rms_rope 0.537＋SDPA 0.143＋to_qkv lin ~1.001）／FF 1.471＋to_out lin（~0.8）；**int8 linear 路徑 3.113 s** 佔 enqueue 74.5 % → 其中 activation 量化 1.007 s（最大單項）＋Hadamard rotation 0.322 s ＋ input_act 0.208 s ＋ int8 GEMM enqueue 0.482 s ＋ eager 本體（weight `.to().contiguous()`、weight.T.contiguous()、scale-back loop、cat、bias add）**0.800 s** ＋ residual 0.042 ＋ hadamard 0.014。**device-async 51.23 s** 的組成只能由 Phase 85 B2 的 torch.profiler（1 chunk：10.109 s profiled）/Phase 84 推論：int8 GEMM（`_int_mm` 1,152 calls／980 ms device per chunk）＋SDPA（366.5 ms／chunk）＋elementwise 量化/rotation（`aten::mul` 1,529、`_to_copy` 2,120 per chunk）＋conv3d/upcast。**Phase 87 可落地建議排序見 §6**：1) int8 linear 的 eager 路徑 per-call weight `.to().contiguous()` 0.8 s enqueue（若 weight 已在 device 且 contiguous 可省；需要 vendor/comfy_kitchen 改 → 影響 parity 風險低，因為只係 no-op 複製）；2) activation 量化/rotation 1.33 s enqueue device work；3) 觀察到 `aten::_int_mm`/`_to_copy` device 佔比大，需 Phase 87 用 torch.profiler 細 scope 再確認；4) 唔建議 SDPA lever（已死，4.6 %）、tile-batch 8（否決）；5) **Roadmap M1.4 誠實 re-scope**：decode 55.4 s floor，VAE stage 現時 61.6 s；要 ≤48–54 s 需要 decode device 工作 −7–13 s（無安全 lever）→ 建議 re-scope 目標為「VAE stage ≤ 57–58 s（decode 55.4＋gap ≤2.6）」，或另立 milestone 投資 C++ VAE 路徑。 |

---

## 1. 背景 / 本階段目標（item 360）

- Roadmap M1.4（`ROADMAP.md` §M1.4）：Video VAE Decode（55.37 s）無損快贏，目標 VAE stage ≤48–54 s，gold parity video relL2 0.0387／cos 0.9994。Phase 85 已把 host-side gap 收乾（3.027 s）並證 SDPA lever 死；Phase 86 要做的是 **拆 decode 55.4 s 內部**（各 op/tile/chunk/weight load/dequant/attention/GN/LN/SiLU/patchify/unpatch/upsample/Python/queue wait），排序 GPU-bound 瓶頸、找可省空間、誠實 re-scope。
- Phase 85（`XPU_PORT_PHASE85.md`，item 350）：B1 套 NIMNIM host toggles（`P11_VAE_TIMERS`/`P11_VAE_ASYNC_IO`/`P11_VAE_AUDIO_THREAD`，default OFF）→ GATE PASS、wall 65.747、total 62.208、decode 55.415、mux 1.632、gap 3.027、輸出 byte-identical；B2 SDPA probe → XPU default SDPA 已是 fused overrideable（`micro_sdpa`），attention 只 366.5 ms/chunk（~4.6 % decode）；FLASH context 只快至 ~1.0 s 上界；EFFICIENT 在 XPU fallback math 慢 9×。**ROII #4 否決**。
- Phase 84（`XPU_PORT_PHASE84.md`，item 340）：env-gated profiling（`P84_VAE_PROFILE=1`）；decode 內 tiled_decode CPU enqueue 只 4.146 s（7.5 %）→ device-bound（92.5 %）；gap 8.452（np.save 4.761 最大）。
- 本階段目標：(1) 由 p85 copy 得 p86 tree，加 env-gated（預設關閉）decode 內部 profiling instrumentation（不改 p85/p84 validated tree、worktree/bot-2/NIMNIM 原檔、不 commit）；(2) 一次 gated decode-profile run（安全；timeout 900 s INT＋45 s grace；單 process/queue/handle；VRAM<28 GiB；host RAM headroom；監控/gate；無 retry、無第二 shape/run）；(3) 文件/交接：`XPU_PORT_PHASE86.md`、`xpu/phase86/patches/`、`samples/p86_vae_decode_profile/`。

---

## 2. 設定

### 2.1 實際 vendor 路徑（同 Phase 52/83/84/85）

- `xpu/phase11/p11_run.py --stage vae` → `run_vae_stage(args, t_total0)`：`torch.load(final_latents.pt)` → `sys.path.insert(0, VENDOR)` → `import comfy.sd, comfy.utils, comfy.model_management as mm` → `comfy.utils.load_torch_file(VIDEO_VAE, safe_load=True, return_metadata=True)` → `comfy.sd.VAE(sd=vsd, metadata=vmd, device=mm.vae_device(), dtype=torch.bfloat16)` → `vvae.decode(x_v.to(device=..., dtype=torch.float32))`（`torch.no_grad()`）→ `frames` → `(frames.clamp(0,1)*255).round().to(torch.uint8).cpu()` → `np.save(frames_uint8.npy)` → PIL previews ×5 → audio VAE（fp32）→ PyAV h264 crf20/preset fast ＋ AAC 32 kHz mux → wav（wave）→ `timings_vae.json`。
- `comfy.sd.VAE.decode`（vendor `sd.py`）→ `memory_used_decode` → `load_models_gpu([patcher], memory_required=…, force_full_load=…)` → preallocate `torch.empty(decode_output_shape(...))`（`comfy_has_chunked_io=True`，**output buffer 在 `comfy.model_management.intermediate_device()` = cpu**）→ `MiniMaxH3VideoVAE.decode(samples, output_buffer=...)`（`z*std+mean` → `decode_temporal` → `_adaptive_decode` → `tiled_decode`（`split_tiles` → `_decode_tile_row` → `_decode_pixels` → `ViT3DDecoder.forward`）→ `blend`/`copy_`（`canvas`）→ `_finalize_pixels` → `write_part` → `output_buffer[:, :, write_pos...]=…`）→ `pixel_samples.to(self.output_device).movedim(1,-1)`。
- 124f／1344×768（latent 37×48×84）：temporal chunks **7**（tokens_chunk_size 5、token_drop 3、token_overlap 2）；spatial tiles/chunk **28**（768: 4 rows × starts [0,160,336,512]、overlaps [96,80,80]；1344: 7 cols × starts [0,176,352,528,704,896,1088]、overlaps [80,80,80,80,64,64]）；**196 tiles total**；`_decode_tile_row` 每 group 最多 4 tiles（`free // (128 MiB × B)`）→ **56 group-forwards**（7 chunks × 4 rows × 2 groups）→ 2016 block-forwards（56 × 36 blocks）→ **8,064 int8 linear calls**（2016 × 4：to_qkv、to_out、w1、w2）/ **2,016 SDPA calls**（2016 × 1）；`rms_rope` 2,016；`_decode_pixels` 56；`tiled_decode` 7；`_decode_tile_row` 28；`unpatchify`/`create_token_ids` 56。
- 量化權重：safetensors 見 144 個 `comfy_quant` keys，全部 `{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}`；decoder 有 144 個 I8 weights（440 個 F32 tensors 其餘）→ `comfy.utils.detect_layer_quantization` → `minimax_ops = comfy.ops.mixed_precision_ops(...)` → 每個 linear 的 weight 是 `QuantizedTensor`（TensorWiseINT8Layout）；`linear_input_act` → `TensorWiseINT8Layout.linear_input_act` → `comfy_kitchen.int8_linear(... convrot=True, convrot_groupsize=256, input_act="rms_norm"/"swiglu", residual=…, residual_scale=…)`。
- **XPU 上實際 backend（本階段 runtime 確認，非假設）**：`comfy_kitchen.registry.get_implementation("int8_linear", kwargs)` → **`comfy_kitchen.backends.eager.quantization.int8_linear`**（`get_capable_backend` = `eager`；`triton` backend 的 `int8_linear` 在 XPU 不被選中）。eager `int8_linear` 的實現＝ activation `_apply_input_act` → weight `.to(device).contiguous()` → `_build_hadamard`（cached dict）→ `_rotate_activation`（`torch.matmul` with Hadamard）→ `quantize_int8_rowwise`（`abs().amax`、clamp、round → int8＋scale）→ `_int8_matmul_accumulate`（`torch._int_mm` → int32）→ **scale-back loop**（`result.float()`、`chunk * (x_scale * weight_scale)`、`.to(out_dtype)`、`torch.cat`、bias add）→ `_apply_residual`（`addcmul`）。**冇 weight dequant**（weight 係 int8；每次只是 `.to(device).contiguous()` 的 no-op 複製）→ **ROII #6「weight dequant cache」的假設對 XPU 唔成立（冇 dequant 可 cache）**；有嘅係 **per-call activation 量化＋rotation＋scale-back**（呢啲係真的 device 工作）。
- attention：`Attention.attend` → `linear_input_act(self.to_qkv, x, "rms_norm", act_weight=pre_norm)` → chunk → `rms_rope`（`comfy.quant_ops.ck.rms_rope_split_half_`；XPU 上 ck＝comfy_kitchen，fused kernel）→ `attention()` → `optimized_attention(query, key, value, self.heads, skip_reshape=True)`（vendor `vae.py` 由 `comfy.ldm.modules.attention` import 的 alias；XPU 上 = `attention_pytorch` → `F.scaled_dot_product_attention` → `_scaled_dot_product_fused_attention_overrideable` → `micro_sdpa`）→ `torch.nan_to_num`。
- 輸出：`frames_uint8.npy` (124, 768, 1344, 3) uint8 383,975,552 B；mp4 5,429,415 B；wav 662,444 B；preview_{000,031,062,093,123}.png。

### 2.2 `/tmp/xuan-xpu-p86` 內容（B70；保留）

- 由 `/tmp/xuan-xpu-p85` `tar` copy（排除大型 `runs/`/`runs_p75_anchor/`/`dump_micro/`/`dump_old/`/`build_baseline/`）；p85 tree 原樣未改。
- 新增／覆寫（B70）：
  - `work/xpu/phase11/p11_run.py`（md5 **cc7562769bfc878adcda66e7cfcd58f5**，instrumented copy）；原檔 `p11_run.py.p86.orig` md5 **3b70db9420bedbac4c39e2bf6071e28a**（= p85 patched 值）保留；
  - `work/xpu/phase11/p86_prof.py`（md5 **fca2a092d50e0c5e6265f3d9319022de**，no-op）；
  - `work/xpu/phase11/p86_prof_impl.py`（md5 **346f6290b0c699bcdbc846177e60ea45**，active profiler＋hooks）；
  - `p86_patch_p11.py`（md5 **5252b727fbd80067bdc4a4d863ab6bc2**；literal-replacement patcher：2 global＋6 run_vae_stage edits）；
  - `p86_p11_run_py.diff`（109 lines）；
  - `p86_run_vae.sh`（md5 **564f40cce5673e747268b32fc0d97b86**）；
  - `vendor_snapshot/ComfyUI/`（唯讀 tar copy，808 MB，`--exclude=__pycache__`；md5 = owner 原值：`comfy/ldm/minimax/vae.py` **46834758bfc58a95c89706249fbc77ca**、`comfy/sd.py` **fb5879f9f71a9d4ba4ceac0322e1bbe0**、`comfy/ops.py` **096aeacedb7e12ff07d1c856c3d9a4d0**）；
  - `runs/p82_default_res8/out/final_latents.pt`（sha256 **a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0** = anchor）；
  - `runs/p86_decode_profile_default_124f/`（唯一新 run）。
- **冇改** worktree validated tree（`xpu/phase11/p11_run.py` 原檔唔郁）、owner vendor、bot-2/NIMNIM 原檔；**冇 build**；**冇 commit**；p85/p84/p83/p82/p81/p75… 保留未改。

### 2.3 source diff（`xpu/phase86/patches/p86_p11_run_py.diff`；`p86_patch_p11.py`）

- 2 個 global edits（只在 tree 的 copy）：
  1. import 區塊：`import p86_prof as PROF`；若 `PROF.enabled()` 則載入 `p86_prof_impl`（`P86_PROF_IMPL` 可覆寫）並建 `Prof()`、註冊 atexit dump。
  2. `VENDOR = os.environ.get("P86_VENDOR") or "<owner path>"`（預設＝owner path，行為不變）。
- 6 個 `run_vae_stage()` 內 edits（每個都係 `if _prof_on:` guard）：
  1. prologue：`_prof_on/_p86/_pp/_pc` + `ev("run_vae_stage_enter")`；
  2. after comfy import：`install_vendor_hooks()` + `install_op_hooks()`；
  3. after video VAE construct：`install_decoder_op_hooks(getattr(vvae, 'first_stage_model', None))` + `ev('video_vae_construct')`；
  4. decode 之前：`plan_for_decode(vvae, x_v.shape)`（pure-Python plan）；decode 前後 `p86.decode_call_wall`；
  5. after frames→uint8：`write_summary(out/p86_decode_profile.json, timings, plan, frames_shape)`；
  6. 結尾：`ev("run_vae_stage_exit")` + 再 `write_summary`（覆寫）。
- 所有 edit 都係 `if _prof_on` guard；`_prof_on = PROF.enabled()` 預設 False；env unset 時只係一堆 `_t=None`、`if False` 分支 → **validated path 不變**（行為相同、無新 math、無輸出改動）。
- `p86_prof_impl.install_vendor_hooks()`（只在 `_prof_on` 時呼叫）：對 `comfy.ldm.minimax.vae` 模組的 class/module-level 函式做 in-place `setattr` wrapper（每個 wrapper 只係 `t=_PC(); try: return orig(*a,**k) finally: P.add(label,t,_PC())`）；唔改原函式 body、唔改 tensor/math；包 `comfy.sd.VAE.decode`（n=2：video + audio；audio 的 span 亦計入，但唔影響 video 的 span）以及 `MiniMaxH3VideoVAE` 的 decode/decode_temporal/tiled_decode/_adaptive_decode/_decode_pixels/_decode_tile_row/_finalize_pixels、`unpatchify`、`create_token_ids`、`ViT3DDecoder.forward`、`TransformerBlock.forward/post_attention`、`Attention.attend/attention/rms_rope`、`FeedForward.forward`。
- `install_op_hooks()`（17 個 op hooks；已對 real vendor 驗過全部 wrap 成功）：見 §0 表。
- `install_decoder_op_hooks(inst)`（75 個 module hooks）：`x_embedder`、`norm_out`、`proj_out`、每 block `norm1`/`norm2`。
- `P86_PROF_SYNC=1`（可選）會在每個 wrapper 之後 `torch.xpu.synchronize(dev)` → 會令跨 span 變成「同步 wall」（量 device 時間用），但會改變 async pipeline 的行為／時間 → **本 run 未開（unset）**，所以上面所有 span 都係「CPU-side enqueue wall」（除 decode 整體係 wall 包含 async wait）。`P86_PROF_TORCH=1`（可選）會在 `vvae.decode` 外圍開 `torch.profiler.profile`（CPU+XPU），本 run **unset**（Phase 85 B2 已證 profiler overhead ~28 %）。
- **量度缺口（誠實記錄）**：`op.eager.int8_linear` 與 `op.ldm.attention_pytorch` 的 counter 在 run 中為 0（`cnt.eager.int8_linear`/`cnt.attention_pytorch` 冇出現）。原因：① vendor `vae.py` 在 import 時以 `from comfy.ldm.modules.attention import optimized_attention` 捕獲咗 `attention_pytorch` 的原函式，wrap `attention_pytorch` 唔會 intercept 該 alias；② comfy_kitchen registry 係 `getattr(self._backends["eager"], "int8_linear")`（`eager` 係 package module，`__init__` 由 `.quantization` import 咗個名 → 嗰個名係另一 reference）；我哋 wrap 的是 `quantization.int8_linear` 與 `attention.attention_pytorch`。**影響**：兩者都被包圍 span 覆蓋（SDPA 由 `vu.attention` 143.1 ms enqueue；eager int8_linear 由 `op.ck.int8_linear` 2,875.7 與其子 op 覆蓋），結論不變；但係 「eager body 的 799.9 ms 未計入」係由算術差（ck.int8_linear − 子 op sum）得出，唔係直接量到的 span（見 §4.3）。Phase 87 若要更精確，需 wrap registry 的 backend module（`registry._backends["eager"].int8_linear`）或 vendor alias。

### 2.4 preflight 檢查（CPU／preflight，冇 GPU 動作）

- `python -m py_compile` OK：`p11_run.py`（instrumented）、`p86_prof.py`、`p86_prof_impl.py`。
- `ast.parse` OK；owner venv import OK（`enabled(default)=False`、`enabled(env=1)=True`、`VENDOR` 預設 = owner path）。
- host smoke（import vendor snapshot，唔做 decode）：`install_vendor_hooks()` + `install_op_hooks()` 成功；`installed.op` 17 項；`comfy.ops.linear_input_act`/`comfy_kitchen.int8_linear`/`eager.int8_linear`/`eager.quantize_int8_rowwise`/`eager._rotate_activation`/`eager._int8_matmul_accumulate`/`attention_pytorch`/`v.decode`/`vu.forward`/`attention.attend` 全部 `__p86_wrapped__ == True`。
- `plan_for_decode` unit（stub FSM 同 vendor 的 `_decode_temporal_chunks`/`split_tiles` 算法）：pad_tokens 0、num_chunks 7、tokens_chunk_size 5、token_overlap 2、vae_ratio 16、vae_ratio_t 4、tile_size 256、tile_overlap_min 64、y_idx [0,160,336,512]、x_idx [0,176,352,528,704,896,1088]、y_overlap [96,80,80]、x_overlap [80,80,80,80,64,64]、tiles_per_chunk 28、tiles_total 196 — **同 Phase 83 的預期完全一致**。
- **修 bug**：`p86_prof_impl` 的 `max_shape` counter 比較（`ex.get("last", 0)` vs `"dim"`）已修（`py_compile` OK）。`P86_PROF_DUMP`/`atexit_dump` 保留（本 run 未用；summary 由 p11_run 寫）。

---

## 3. B — 唯一 gated decode-profile run

### 3.1 指令 / 安全 envelope（同 Phase 83/84/85 的 `p83/p84/p85_run_vae.sh`）

- `p86_run_vae.sh <tag> <timeout_s>`：baseline gate（resets/oops/oom/zombies 必須 0，否則 exit 4、唔跑）→ 2 s xpu-smi sampler ＋ 2 s host MemAvailable sampler → `timeout -k 45 --signal=INT 900` → `p11_run.py --stage vae … --name xuan_p86_$TAG` → `snap after` → before/after gate → PASS/FAIL；**no retry**。exports（`P86_VAE_DECODE_PROF=1`、`P86_VENDOR=$R/vendor_snapshot/ComfyUI`、`P11_VAE_TIMERS=1`、`P11_VAE_ASYNC_IO=1`、`P11_VAE_AUDIO_THREAD=1`、`PYTHONUNBUFFERED=1`）**喺 env_snapshot 之前**（p85 的 cosmetic bug 已修）。
- 單 process／queue／handle（before/after `pgrep p11_run.py` = 0）；timeout 900 s INT＋45 s grace；VRAM < 28 GiB（peak 6,329 MiB）；host RAM headroom（avail min 24,610 MiB）。
- latents：`$R/runs/p82_default_res8/out/final_latents.pt`，sha256 **a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0**（= p82 default anchors，同 p83/p84/p85）。
- env snapshot（B70 `/tmp/xuan-xpu-p86/runs/p86_decode_profile_default_124f/env_snapshot.txt`）：src md5 cc756276…（patched）、3b70db94…（orig）、p86_prof fca2a092…、p86_prof_impl 346f6290…、vendor snapshot 46834758…/fb5879f9…/096aeace…、libp10dit 7451dda5…、python 2.15.0+xpu、latents a211c114…。
- gate：`RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`；"GATE: PASS (rc=0, resets 0->0, oops 0->0, oom 0->0, zombies 0->0)"。

### 3.2 結果

| 項目 | Phase 83 | Phase 84 | Phase 85 B1 | **p86（本次）** | Δ vs p85 |
|---|---:|---:|---:|---:|---:|
| wall_s（runner） | 70.968 | 68.860 | 65.747 | **65.372** | −0.375（noise） |
| total_s（timings_vae） | 69.624 | 67.579 | 62.208 | **61.613** | −0.595 |
| video_vae_load_s | 0.175 | 0.116 | 0.171 | 0.172 | +0.001 |
| video_vae_decode_s | 55.526 | 55.417 | 55.415 | **55.407** | −0.008 |
| audio_vae_decode_s | 1.833 | 1.816 | （thread 1.812） | （thread 1.807） | −0.005 |
| mux_s | 1.747 | 1.701 | 1.632 | **1.585** | −0.047 |
| **timings-internal gap**（total − decode − aload − adec − mux − vload） | 9.992（同式） | 8.452 | 3.027 | **2.569** | −0.458 |
| wall − total | 1.343 | 1.281 | 3.539 | 3.759 | +0.22（thread accounting） |
| VRAM peak / avg (MiB) | 6,296 / 5,590 | 6,296 / 5,763 | 6,296 / 5,483 | **6,329 / 5,561.7** | +33 |
| host avail min / max (MiB) | 24,796 / 29,065 | 25,769 / 29,072 | 23,959 / 29,021 | **24,610 / 29,047** | — |
| power peak / avg (W) | 253 / 203.4 | 252 / 206.8 | 252 / 207.8 | **254 / 211.3** | +2 |
| core / mem temp peak (°C) | 57 / 66 | 56 / 66 | 56 / 66 | **56 / 64** | — |
| util peak / avg | 100 / 77.8 | 100 / 79.4 | 100 / 77.5 | **100 / 81.4** | — |
| resets / oops / oom / zombies | 0→0 | 0→0 | 0→0 | **0→0 / 0→0 / 0→0 / 0→0** | — |
| healthy | 3→3 | 3→3 | 3→3 | **3→3** | — |
| mon / host samples | 32 / 37 | 31 / 36 | 30 / 34 | **30 / 34** | — |

**p86 `p84_segments`（`timings_vae.json`）：**

| segment | s | 解釋 |
|---|---:|---|
| t_load_latents_s | 0.0091 | `torch.load(final_latents.pt)` |
| t_comfy_import_s | 1.8102 | cumulative from t_total0（load＋comfy import）→ import only **1.8011** |
| t_video_load_s | 0.1718 | safetensors load＋VAE construct |
| t_decode_s | 55.4069 | `vvae.decode`（＋ `torch.xpu.synchronize()` when TIMERS=1） |
| t_uint8_d2h_s | 0.4139 | `(frames.clamp(0,1)*255).round().to(uint8).cpu()` |
| t_np_save_s | 4.8511 | artifact thread（out-of-band） |
| t_previews_s | 1.0886 | artifact thread（out-of-band） |
| t_audio_load_s | 0.0739 | audio thread |
| t_audio_decode_s | 1.8069 | audio thread |
| t_av_import_s | 0.0455 | main thread（`import av`） |
| t_mux_s | 1.5848 | main thread（PyAV h264＋AAC mux） |

**Gap 分解（p86，2.569 s）：**

| item | s |
|---|---:|
| comfy import（1.8102 − 0.0091） | 1.8011 |
| frames→uint8→CPU | 0.4139 |
| av import | 0.0455 |
| residual（audio_out detach／json／prints／timer overhead；`timings["total_s"]` 量度點之前） | 0.3085 |
| **sum** | **2.5690** |

**p86 decode 內部（`p86_decode_profile.json`；全部 CPU-side enqueue wall，除 decode 整體 wall 包含 async wait）：**

| span | n | total ms | % of decode_s (55.407 s) | 解釋 |
|---|---:|---:|---:|---|
| `p86.decode_call_wall` | 1 | 55,402.87 | 99.99 % | `vvae.decode(vlat)` 的 wall（= decode 主體） |
| `v.decode` | 1 | 55,071.17 | 99.39 % | `MiniMaxH3VideoVAE.decode`（z*std+mean → decode_temporal） |
| `v.decode_temporal` | 1 | 55,021.57 | 99.30 % | 7 chunks loop |
| `sd.decode`（video＋audio 合計） | 2 | 57,209.59 | — | video 55,071.17 ＋ audio 1,806.9；audio 既 decode 由 audio thread 呼叫，但計入同一 accumulator |
| **`v.tiled_decode`**（7 chunks；CPU enqueue wall） | 7 | **4,175.42** | **7.54 %** | = `v._adaptive_decode` 4,175.45；**其餘 51,231.5 ms（92.46 %）係 device-async queue wait** |
| `v._decode_pixels` | 56 | 4,116.83 | 7.43 % | 每次 group-forward 的 `_decode_pixels`（`self.decoder(post_quant_conv(z))`） |
| `vu.forward`（ViT3DDecoder.forward） | 56 | 4,097.89 | 7.40 % | 56 個 batched-4 group-forward |
| `vu.block_forward`（TransformerBlock.forward） | 2,016 | 3,864.40 | 6.97 % | 36 blocks × 56；**1.917 ms/block**（enqueue） |
| `vu.attend` | 2,016 | 1,681.47 | 3.03 % | = to_qkv lin（~1,001.4）＋ rms_rope 537.0 ＋ vu.attention 143.1 |
| `vu.post_attention` | 2,016 | 2,176.55 | 3.93 % | = to_out lin ＋ norm2（摺入 to_out 的 linear_input_act）＋ ff_forward 1,471.45 |
| `vu.ff_forward`（FeedForward.forward） | 2,016 | 1,471.45 | 2.66 % | w1（rms_norm swiglu 摺入）＋ w2（swiglu residual 摺入） |
| `vu.rms_rope`（q/k norm+rope；fused ck kernel） | 2,016 | 536.98 | 0.97 % | `op.ck.rms_rope_split_half_` 527.49 ms（enqueue） |
| `vu.attention`（`optimized_attention` call = SDPA） | 2,016 | 143.10 | 0.26 % | enqueue wall（device 時間 366.5 ms/chunk 由 Phase 85 B2 量） |
| `op.linear_input_act` | 8,064 | 3,112.54 | 5.62 % | 4 linears × 2016（to_qkv、to_out、w1、w2）；0.386 ms/call |
| `op.tw8.linear_input_act` | 8,064 | 2,897.53 | 5.23 % | → ck.int8_linear；殘餘 215.0 = norm/act weight cast 等 |
| `op.ck.int8_linear` | 8,064 | 2,875.74 | 5.19 % | dispatch wrapper |
| ↳ `op.eager.quantize_int8_rowwise` | 8,064 | **1,007.30** | **1.82 %** | **activation 量化（abs/amax/round/int8＋scale）— 最大單項 enqueue** |
| ↳ `op.eager.int8_matmul_accumulate` | 8,064 | 482.23 | 0.87 % | `torch._int_mm`（int8 GEMM）enqueue |
| ↳ `op.eager.rotate_activation` | 8,064 | 322.07 | 0.58 % | convrot Hadamard rotation（`torch.matmul`） |
| ↳ `op.eager.apply_input_act` | 8,064 | 207.84 | 0.38 % | rms_norm（pre-norm）/ swiglu（w1） |
| ↳ `op.eager.apply_residual` | 8,064 | 42.11 | 0.08 % | addcmul（residual_scale） |
| ↳ `op.eager.build_hadamard` | 8,064 | 14.22 | 0.03 % | cached（first call 後 dict hit） |
| ↳ **未計入（算術差）** | — | **799.94** | 1.44 % | eager `int8_linear` 本體：weight `.to(device).contiguous()`、`weight.T.contiguous()`、scale-back loop（`result.float()`、`* chunk_scales`、`.to(out_dtype)`、`torch.cat`）、bias add |
| `op.cast_bias_weight` | 12,096 | 103.38 | 0.19 % | vendor weight staging（device 已是 xpu；no-op 級） |
| `op.mm.load_models_gpu` | 2 | 407.95 | 0.74 % | decode 開始時的一次性 weight load（+audio） |
| `vu.create_token_ids` | 56 | 31.47 | 0.06 % | token ids（每次 group-forward） |
| `mod.proj_out` | 56 | 24.10 | 0.04 % | proj_out linear（`Linear(dim, 3*4*16*16)`） |
| `mod.x_embedder` | 56 | 13.46 | 0.02 % | x_embedder linear |
| `mod.norm_out` | 56 | 1.89 | 0.00 % | LayerNorm |
| `vu.unpatchify` | 56 | 1.00 | 0.00 % | permute/reshape |
| `v._finalize_pixels` | 8 | 0.38 | 0.00 % | de-norm + clamp |
| `v._decode_tile_row`（generator 建立） | 28 | 0.09 | 0.00 % | 只是 generator 建立（實際工作在 next()） |

**Counters（`p86_decode_profile.json`）：** `cnt.video_decode 1`、`cnt.tiled_decode 7`、`cnt._adaptive_decode 7`、`cnt._decode_pixels 56`、`cnt._decode_tile_row 28`、`cnt.block_forward 4088`（= 2016 × 2 ＋ 56：`TransformerBlock.forward` 的 wrapper（2016）＋ `TransformerBlock.post_attention`（2016，共用 `S_CNT_BLOCK`）＋ `ViT3DDecoder.forward`（56）— counter 重疊，唔影響時間；span 的 n=2016 正確）、`cnt.rms_rope 2016`、`cnt.linear_input_act 8064`、`cnt.int8_linear 8064`、`cnt.quantize_int8_rowwise 8064`、`cnt.rotate_activation 8064`、`cnt.int8_matmul_accumulate 8064`、`cnt.apply_input_act 8064`、`cnt.cast_bias_weight 12096`。**max_shape**：`v.decode` [37,48,84]、`v.decode_temporal` [37,48,84]、`v.tiled_decode`/[7,48,84]、`v._decode_pixels` [7,16,16]、`v._decode_tile_row` [7,16,84]、`v._finalize_pixels` [17,768,1344]；plan：**7 chunks、28 tiles/chunk、196 tiles total、pad_tokens 0、tile_size 256、tile_overlap_min 64、vae_ratio 16、vae_ratio_t 4、y_idx [0,160,336,512]、x_idx [0,176,352,528,704,896,1088]、y_overlap [96,80,80]、x_overlap [80,80,80,80,64,64]**。**events**：`run_vae_stage_enter`（t_ms −1798174447929.865 — 時基 bug：entry 用 `time.perf_counter()` 而非 `_PC()`，屬 cosmetic）、`vendor_hooks_installed` 1811.064、1811.090（n=17）、`decoder_hooks_installed=75` 1983.065、`video_vae_construct load_s=0.1718` 1983.070、`run_vae_stage_exit`。

### 3.3 輸出 parity（byte-level；same latents a211c114…）

| artifact | sha256 | 對 anchor |
|---|---|---|
| `xuan_p86_p86_decode_profile_default_124f.mp4` (5,429,415 B) | **3a4c13dad9d8416860637d7f26287352b2ee2d1dddb29ee95303b06378f0f0e1** | = p83/p84/p85 anchor ✓ |
| `.wav` (662,444 B) | **d5bb3569ade45bfb6bd202b973345b192b41266c2040005d462b4ab7cbb6f07d** | = anchor ✓ |
| `frames_uint8.npy` (383,975,552 B) | **75ce3e6abce2bb6de572dac304f06d9cc50ce9fe21c96e4198dc3376feeb3dc4** | = anchor ✓ |
| preview_000.png | 2e37249472eca6d617dc57d93614164e95905293cb50c4ca5be2ed36425e5c00 | = p83/p84/p85 ✓ |
| preview_031.png | e6eed331ebe4479bbfc22f6eefbc6d77826b26bf31c441ae4d6851fb3f090055 | ✓ |
| preview_062.png | ec59a466118193d75f720b08ba7f1932c09a14ed95e8f40a604f3649904bcbc0 | ✓ |
| preview_093.png | 5284dc114e094e8efdff546b2c689f8c280e55269f33415fb83cc950851c354e | ✓ |
| preview_123.png | a0b78a1d19eb65a791357ac12770f5216c8839a15e3e795ccc83d7ca20b0c34c | ✓ |

→ **profiler 完全唔影響輸出**（pixels／mp4／wav 全部 byte-identical）；**無需量 relL2/PSNR**，gold parity gate（relL2 ≤ 0.0387／cos ≥ 0.9994）不變（same pixels → same frames → same gold gate）。

### 3.4 wall − total = 3.759 s（thread accounting）

- 同 Phase 85 §3.4：`timings["total_s"]` = 61.613 係由 `t_total0` 起到 mux 完（`timings["mux_s"]` 之後）；**`art_thread.join()` 係在 `total_s` 之後**（patch 位置），artifact thread 的尾數（np.save 4.851＋previews 1.089 = 5.940 s，同 audio thread 1.88 s 及 mux 1.585 s 重疊）會落入 `wall − total`。
- p86 的 `wall − total` 3.759 s = `process start + torch import`（~1.28 s，同 p84 的 1.281 一致）＋ artifact thread 尾數 join／wav 寫／json dump（~2.48 s）。屬會計效應，非 regression（wall 65.372 vs p85 65.747 係更低的）。

### 3.5 gates / health（p86）

- gate.log before（19:48:Z）：resets 0 / oops 0 / oom 0 / zombies 0 / healthy 3 / avail 28,999 MiB / GPU util 0 % / 58 W / 41 °C / GPU 228 MiB / ps nodata=1 / leftover 0。
- gate.log after（19:50:13Z）：resets 0 / oops 0 / oom 0 / zombies 0 / healthy 3 / avail 28,688 MiB / util 0 % / 62 W / 48 °C core、54 °C mem / GPU 415 MiB / leftover 0。
- `RESET_BEFORE=0 RESET_AFTER=0`、`OOPS 0→0`、`OOM 0→0`、`ZOMBIES 0→0`；"GATE: PASS (rc=0, resets 0->0, oops 0->0, oom 0->0, zombies 0->0)"。
- 收尾（19:50:49Z）：resets 0 / oops 0 / oom 0 / zombies 0 / healthy 3 / util 0 / 59 W / 43 °C core、48 °C mem / GPU 228 MiB idle / avail 29,017 MiB / leftover 0 / ps nodata=1。**0 事故**。

---

## 4. decode 55.4 s 內部拆解（排序）

### 4.1 最大 GPU-bound 瓶頸排序（device-async 51.23 s；enqueue 4.175 s）

**A. device-async（92.46 % = 51,231.5 ms）** — 這部分係 torch-xpu queued kernels 的執行時間，無法用 enqueue wall 的 hook 直接切開；唯一可用的「客觀切面」係 Phase 85 B2 的 1-chunk `torch.profiler`（profiled 10.109 s/chunk vs 非 profiled ~7.9 s/chunk → overhead ~28 %）與 Phase 84 的 torch.profiler device 表。由該資料（per chunk；×7 ≈ 全 decode）推得排序：

1. **int8 GEMM（`torch._int_mm` / gemm_kernel）** — per chunk `aten::_int_mm` 1,152 calls／**979.8 ms device**；`gemm_kernel` 2,320 calls／1,193.0 ms。×7 ≈ **6.9–8.4 s**（最大 device 項）。8,064 個 int8 linear 呼叫（= 56 group-forward × 36 blocks × 4）對應 1,152 int8_mm calls/chunk（= 8 group-forward × 36 blocks × 4；1,152 × 7 = 8,064 — 完全吻合）。
2. **elementwise / cast-move（`aten::_to_copy` 7,255 calls／2,119.8 ms；`aten::mul` 3,592／1,528.9 ms；`aten::copy_` 含 Memcpy D2M；`aten::cat` 1,813／561.9 ms；`aten::abs`/`div`/`add` 各 300–400 ms）** — 呢啲係 int8 linear 的 **activation 量化＋rotation＋scale-back** 的同一個 eager 路徑的 device 工作（`abs/amax`、`div`、`round`、`cast`、`matmul` for rotation、`mul` by scale、`cat`、`bias add`）＋ `_to_copy` 的 weight `.to(device).contiguous()` 每次呼叫。×7 ≈ **10.6 s（`_to_copy`）＋10.7 s（`mul`）＋3.9 s（`cat`）＋2.7 s（abs/div/add）**（注意：呢啲係 profiler 的「device time 總和（含 children）」的粗略值，同 Phase 85 §4.3 的警語一致：部分 parent op 有雙重計數）。
3. **SDPA（`micro_sdpa` 366.5 ms/chunk × 288 calls）** — ×7 ≈ **2.57 s（≈4.6 %）**；`vu.attention` enqueue 只 143.1 ms。
4. **rms_rope（`comfy_kitchen::rms_rope_split_half_` 694.2 ms/chunk × 288）** — ×7 ≈ **4.86 s**（device；fused RMSNorm+RoPE kernel）。
5. **fused RMSNorm（`aten::_fused_rms_norm` 209.2 ms/chunk × 1,152）** — ×7 ≈ 1.46 s；`aten::add`/`mul` 等 epilogue。
6. **其餘（unpatchify/permute、finalize、blend、output_buffer D2H/copy、conv3d/upcast）** — 相對小。

**註**：Phase 84/85 的 profiler data 係 1 個 chunk（video_latent[:, :, :7]）＋ torch.profiler overhead ~28 %，所以上面「×7」的 extrapolation 只可用作**排序**（唔係精確秒數）；Phase 86 的 enqueue-wall hooks 係全 7 chunk 的量度，兩套資料互相印證：**enqueue 側的 3.113 s int8 linear 路徑（其中 activation 量化 1.007 s、rotation 0.322、input_act 0.208、int8 GEMM enqueue 0.482、eager 本體 0.800）＝ 74.5 % 的 enqueue 時間；device 側對應的 elementwise 量化/rotation/scale-back 亦係最大項（同 int8 GEMM 及 SDPA 並列）**。

### 4.2 enqueue（4.175 s）的百分比排序

| # | span | ms | % of enqueue (4,175.4) |
|---|---|---:|---:|
| 1 | `vu.forward`（56 group-forward；`ViT3DDecoder.forward`） | 4,097.89 | 98.1 % |
| 2 | `vu.block_forward`（2,016；36 blocks） | 3,864.40 | 92.6 % |
| 3 | ↳ `vu.post_attention` | 2,176.55 | 52.1 % |
| 4 | ↳ `vu.attend` | 1,681.47 | 40.3 % |
| 5 | ↳ `vu.ff_forward` | 1,471.45 | 35.2 % |
| 6 | `op.linear_input_act`（8,064 個 linear） | 3,112.54 | 74.5 % |
| 7 | ↳ `op.ck.int8_linear` | 2,875.74 | 68.9 % |
| 8 | ↳↳ `quantize_int8_rowwise` | 1,007.30 | 24.1 % |
| 9 | ↳↳ eager 本體（weight .to/.contiguous、scale-back loop、cat、bias） | 799.94（算術差） | 19.2 % |
| 10 | ↳↳ `int8_matmul_accumulate` | 482.23 | 11.5 % |
| 11 | ↳↳ `rotate_activation` | 322.07 | 7.7 % |
| 12 | ↳↳ `apply_input_act`（rms_norm/swiglu） | 207.84 | 5.0 % |
| 13 | `vu.rms_rope` | 536.98 | 12.9 % |
| 14 | `op.mm.load_models_gpu`（一次性） | 407.95 | 9.8 % |
| 15 | `op.cast_bias_weight`（12,096 次 no-op 級） | 103.38 | 2.5 % |
| 16 | `vu.attention`（SDPA call） | 143.10 | 3.4 % |
| 17 | `apply_residual` | 42.11 | 1.0 % |
| 18 | `create_token_ids` | 31.47 | 0.8 % |
| 19 | `proj_out` | 24.10 | 0.6 % |
| 20 | `x_embedder` | 13.46 | 0.3 % |
| 21 | `build_hadamard`（cached） | 14.22 | 0.3 % |

（注意：`vu.attend`／`vu.post_attention`／`vu.ff_forward` 同 `op.linear_input_act` 係 nested，唔可以相加。）

### 4.3 「unaccounted 799.9 ms」的內容（誠實說明）

- 由 `op.ck.int8_linear`（2,875.74 ms）減去其子 op（quantize 1,007.30＋mm_acc 482.23＋rotate 322.07＋input_act 207.84＋residual 42.11＋hadamard 14.22 = 2,075.76）得 **799.94 ms**。
- 這對應 eager `int8_linear` 的 body（見 §2.1）：weight `.to(device).contiguous()`（每次 8,064 calls；weight 已是 xpu、應為 no-op 複製，但 `.contiguous()` 仍會做一次）；`weight.T.contiguous()`（轉置→contiguous 拷貝，**每次 8,064 calls** — 每個 weight 6–30 MB）；scale-back loop（`result.float()`、`chunk * chunk_scales`、`.to(out_dtype)`、`torch.cat`）、bias add。**這係 enqueue 的「weight staging」**（唔係 dequant）。

---

## 5. 可省空間（誠實）

| leverage | 量度基礎 | 可能省（上界） | 風險／難度 | 評價 |
|---|---:|---:|---|---|
| (a) eager `int8_linear` 的 per-call `weight.to(device).contiguous()` + `weight.T.contiguous()` | enqueue 799.9 ms（算術差，非直接 span） | **≤ 0.8 s（enqueue）**；device 側的 `_to_copy`（每個 weight 6–30 MB × 8,064 calls；可能係 device memcpy 而非 no-op）可能更多 | **要改 comfy_kitchen（vendor venv 係 owner 唯讀 → 唔可動）** 或 vendor `ops` 層；要 cache `weight.T.contiguous()`（記憶體 3.6 GB VRAM？） → VRAM 仍 < 28 GiB。**parity 風險低**（只係 no-op 複製），但要驗 byte-identical | 可行但要 vendor-touch（Phase 87 候選 #1） |
| (b) activation 量化＋rotation＋input_act（device 工作） | enqueue：quantize 1.007＋rotate 0.322＋input_act 0.208 = 1.537 s；device 側 Phase 85 見到 `aten::mul` 1,529 ms、`_to_copy` 2,120 ms、`abs/div/add` ~1.1 s per chunk（×7 大） | **估 ~2–4 s device**（若能用 fused kernel 或 torch.compile） | 高：要改 comfy_kitchen eager 路徑（owner venv 唯讀）或 vendor `Attention`/`FeedForward` 的 `linear_input_act` 呼叫；多數 path 係 Python-level，可用 torch.compile 包，但 XPU 的 inductor 成熟度／編譯時間（~幾十秒？）要驗；parity（float order）要驗 | 最大潛力，但難度最高（Phase 87 研究） |
| (c) int8 GEMM（`_int_mm`） | device ~6.9–8.4 s | — | 已係 int8 tensor core；XPU 上用 `torch._int_mm`（oneDNN） | 無 lever（除非換 GEMM kernel/library） |
| (d) SDPA | 2.57 s（4.6 %）；FLASH standalone 0.446 vs default 0.731 ms → ~1.0 s 上界 | ≤1.0 s | 已 rejected（Phase 85）；float-order 改變、效益 < noise 2 s | 唔做 |
| (e) rms_rope | device ~4.86 s（Phase 85 probe 694.2 ms/chunk） | — | 已係 fused ck kernel；`comfy.rmsnorm` 已在 `op.ck.rms_rope_split_half_`（527.5 ms enqueue） | 無明顯 lever |
| (f) tile/batch 調優 | tile_size 256→512 ⇒ 105 tiles（估 −45 % tile 數 → enqueue −45 % ≈ −1.9 s）；但 Phase 40/Phase 40 報告已 negative（重算 overlap 變多／VRAM 升） | 估 −1.5 至 −2 s，但有重複計算；**RISK** | Phase 84 已註明「tile-batch 8（否決）／tile enlargement negative」 | 唔建議 repeat；可重測但係 research |
| (g) fused norm+act | enqueue input_act 0.208 s | — | 已摺入 ck.int8_linear（`input_act` 係 ck 的 fused 參數） | 已做咗 |
| (h) streaming chunked mux | Phase-85 design：−2–3 s wall（overlap mux 與 decode tail） | wall −2–3 s（total −2–3 s） | vendor-touch（`decode_temporal` 每 chunk finalize → runner D2H+encode per chunk；bitstream framing 可能變 → frame-exact compare） | **Phase 87 較實在的候選**（對 wall/total，不對 decode） |
| (i) C++ VAE path | 另一條 stack：Phase 29 standalone 274.85 s（vs 55.37） | — | 要另立 milestone 投資（C++ `video_vae` path 完全唔同、無 conformance） | 唔係 Phase 87 嘅 short-term lever |
| (j) output buffer 在 CPU（`intermediate_device()` = cpu）→ `write_part` 的 D2H | Phase 85 probe：`Memcpy D2M` 6.75 s ×2 per chunk（profiler 雙重計數）；enqueue 的 `v._finalize_pixels` 只 0.38 ms（因為 write_part copy 係 async） | 未知；可能係 device 同步點（vendor `VAE.decode` 的 `pixel_samples.to(self.output_device)` on CPU → 無 sync） | 要改 `model_management.intermediate_device()`（global，影響其他 VAE）或 vendor；需量度 | research（Phase 87 可查） |

**結論**：整體可省（唔計 research 級）≈ (a) 0.8 s enqueue ＋ (h) 2–3 s wall；**decode 55.4 s 的其餘 ~50 s 係 device 工作，冇安全 lever**。

---

## 6. 與 Phase 83/84/85 anchors 對照 && Phase 87 建議

| 來源主張 | 本次結果 | 判定 |
|---|---|---|
| Phase 84：decode 92.5 % device-async | 92.46 %（tiled_decode enqueue 4,175.4 / decode 55,406.9） | **成立**（一致） |
| Phase 84：tiled_decode 4.146 s | 4.175 s（7 chunks） | **成立**（一致） |
| Phase 85 B2：attention 366.5 ms/chunk（~4.6 %） | enqueue `vu.attention` 143.1 ms（全 7 chunk enqueue）；device 由 B2 推 ~2.57 s | **成立** |
| ROII #6 weight-dequant cache | **XPU 上 int8 linear 走 eager 路徑，冇 weight dequant**（weight 係 int8，冇反量化）；有嘅係 per-call `weight.to().contiguous()`＋`weight.T.contiguous()`（enqueue 0.800 s）＋activation 量化（1.007 s）＋rotation（0.322 s）＋scale-back | **假設部分不成立**：冇 dequant 可 cache；但有 weight 拷貝可 cache（→ lever (a)） |
| int8 GEMM 980 ms/chunk（B2） | enqueue `int8_matmul_accumulate` 482.2 ms（enqueue wall）；device ~980 ms/chunk | 一致（enqueue ≪ device） |
| tile-batch 8（否決）／tile enlargement negative | 未重測（否決） | — |
| 輸出 byte-identical | mp4/wav/frames/5 previews 全部 match | **成立** |
| 預期 stage wall 65.7 → 65.4 | 65.372（noise ±1–2 s） | 一致 |

**Phase 87 建議（優先序）**：
1. **Streaming chunked mux**（Phase-85 design）：decode_temporal 每 chunk finalize → runner D2H+encode per chunk；估 wall −2–3 s、total −2–3 s；vendor-touch；要 frame-exact compare（bitstream framing 可能變）。
2. **vendor-side int8 linear weight 拷貝 cache**：在 `comfy.ops.linear_input_act` 或少數 wrapper 層 cache `weight.T.contiguous()`（+ 避免每 call `.to().contiguous()`）；估 enqueue −0.8 s（device 側的 `_to_copy` 亦會少，可能更多）；要驗 byte-identical；VRAM ＋~3.6 GB（peak ~10 GiB < 28）。**需要改的是 vendor/owner venv（唯讀）→ 要另立 policy（例如 tree 內 vendor snapshot 改）**。
3. **torch.compile / Inductor on XPU**：把 `int8_linear` 的 eager 子 op（quantize+rotate+mm+scale-back）或整個 `TransformerBlock.forward` 包 compile；估 device −2–4 s；需驗 inductor 支援（XPU backend）、編譯時間、parity。
4. **output_buffer / intermediate_device 的 D2H 線索**：查 `write_part` 的 device→CPU copy 是否同步點。
5. **Roadmap M1.4 誠實 re-scope**：decode **55.4 s 係 GPU-bound floor**（92.46 % device），VAE stage 現時 **61.6 s（total）／65.4 s（wall）**；要 ≤48–54 s 需要 decode device 工作 −7–13 s（本階段找不到安全 lever）→ 建議 **re-scope 目標為「VAE stage ≤ 57–58 s（decode 55.4＋gap ≤2.6）」**，或另立 milestone 投資 C++ VAE 路徑／torch.compile。

---

## 7. 檔案 / 交接

- 報告：`XPU_PORT_PHASE86.md`（本檔）。
- patches（`xpu/phase86/patches/`）：`p86_prof.py`（no-op）、`p86_prof_impl.py`（active profiler＋hooks）、`p86_patch_p11.py`（patcher）、`p86_p11_run_py.diff`（109 lines）。README 見 `xpu/phase86/patches/README-PHASE86.md`。
- samples（`samples/p86_vae_decode_profile/`）：
  - `scripts/`：`p86_run_vae.sh`（gated runner，md5 564f40cc…）、`NOTE-md5.txt`。
  - `runs/p86_decode_profile_default_124f/`：`p86_decode_profile.json`、`timings_vae.json`、`run.log`、`gate.log`、`env_snapshot.txt`、`mon.log`、`host_mem.log`、`mon_summary.json`、`rc.txt`、`wall.txt`、`out/`（`p86_decode_profile.json`、`timings_vae.json`、`sha256sums.txt`）。**大檔（frames_uint8.npy 384 MB、mp4 5.43 MB、wav 662 KB、preview×5）留 B70 `/tmp/xuan-xpu-p86/runs/p86_decode_profile_default_124f/out/`（唔入 git）。**
- B70 保留：`/tmp/xuan-xpu-p86`（tree＋`p86_prof.py`/`p86_prof_impl.py`/`p86_patch_p11.py`/`p86_run_vae.sh`/`vendor_snapshot/`/`runs/…`）；`/tmp/xuan-xpu-p85`、`p84`、`p83`、`p82`、`p81`、`p75`… 未改。
- **未 commit**；工作樹 `xpu/phase86/`＋`samples/p86_vae_decode_profile/`＋`XPU_PORT_PHASE86.md` 為新增。

---

## 8. 合規 checklist

- [x] p86 tree 由 p85 `cp`；p85/p84/validated tree 未改；worktree 原檔未動（只加新檔）；bot-2/NIMNIM 原檔唯讀；未 commit；未傳私密資料。
- [x] env-gated（`P86_VAE_DECODE_PROF=1`；default OFF → no-op）；patch clean（`--check` OK）；**冇改 vendor 原檔**（vendor snapshot 唯讀 copy，md5 = owner 原值）；未動 HIP/C++ `video_vae` path；未改 owner venv／`~/h3-intel`／系統／模型／容器；未 reboot/poweroff。
- [x] 單 process／queue／handle（before/after leftover 0）；timeout 900 s INT＋45 s grace；VRAM < 28 GiB（peak 6,329 MiB）；host RAM headroom（avail min 24,610 MiB）；單 xpu-smi 2 s sampler＋host MemAvailable 2 s sampler；before/after gate；**冇 retry**；**1 gated run total**（無第二 shape／run）。
- [x] 任何 kernel launch ≤98,304 WI／SLM≤131,072 B：**無新 kernel／無新 C++／無新 SYCL**（純 Python wrapper/timers；torch-xpu 內核為 torch 內建）。
- [x] 0 reset（0→0）、0 Oops、0 OOM、0 zombie、healthy 3→3、GPU idle owner healthy；0 事故。
- [x] 輸出 parity：mp4/wav/frames/5 previews 全部 byte-identical to anchors；gold parity 不變。
- [x] 文件：`XPU_PORT_PHASE86.md`、`xpu/phase86/patches/`、`samples/p86_vae_decode_profile/`。

---

*（本檔由 Phase 86 工作 session 撰寫；所有數字取自 B70 `/tmp/xuan-xpu-p86/runs/…` 的 run.log／timings_vae.json／p86_decode_profile.json／gate.log／mon_summary.json 與 `samples/p86_vae_decode_profile/` 內的拷貝；Phase 83/84/85 數字引自 `XPU_PORT_PHASE83.md`／`XPU_PORT_PHASE84.md`／`XPU_PORT_PHASE85.md` 與 `samples/` 內的對應檔。未 commit。）*
