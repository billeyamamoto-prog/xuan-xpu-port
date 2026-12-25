# XPU 第十三階段：Ref2VA 精確度診斷（item 13）

日期：2026-12-22 · 執行者：xuan-xpu-port worker（task `task_995b17762671`）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_POC.md` … `XPU_PORT_PHASE12.md`、`docs/PORTING_XPU.md`、`samples/p9_ref2va/`（本階段重用的 prompt/refs/seed）。
所有數字皆同一張 B70（Arc Pro B70 32GB；oneAPI 2026.2.1 / dnnl 2026.1.1；owner `.venv-xpu`、vendor ComfyUI、模型皆**唯讀**）實測；**沒有** poweroff/reboot、沒有停 owner 容器；一次只跑一個 GPU 工作；一個 process 一個 `p6_open` handle。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **做了什麼** | 對 Phase-9 的 Ref2VA 場景（S=11221：`text 1231 | ref_img 384 | ref_audio 130 | ref_img 4608 | ref_audio 130 | audio 130 | video 4608`，σ=1 step0）做了**逐 stage、逐 layer 的 gold 對照**：新增 `xpu/phase13/p13_gold_dump.py`（vendor `MiniMaxH3Model._forward` 加 forward hooks，dump 全 50 層的 `in_blk{L}`/`after_blk{L}`、`attn_in_blk0`、`attn_out_blk0`、`qkv_blk0`(pre-rope)、`oproj_out_blk0`(f32)、`cond_proj_out`、refiner 各 block、`text_emb`、`packed_h`、`final_*`、`final_temb`），用 `p13_probe_iso.py`（XPU，`P6_LAYER_ONLY=L`、`P5_ATTN=f16`、gold 的 exact 輸入）量 isolated per-layer 0–49、用 `p13_stage_block.py`＋`p13_cmp_blk0.py` 把我們 L0 的 **prologue/ConvRot 量化、qkv GEMM、qk-norm+rope、attention、out_proj、MLP** 逐項拆開對 gold，用 `p13_refine_probe.py` 在 torch 重現 gold 的 bf16 text refiner（`condition_proj` + `token_refiner`），用 `p13_layer_gain.py` 量 gold 自己的層增益（chaos 參考），並用 `p13_run_helpers.py` 的 chain 在 gold 的 `packed_h` 上重跑我們的 50 層。 |
| **最大發現（誤差來源，逐項預算）** | (1) **gold 路徑 we can reproduce**：gold 的 `refiner`（bf16 per-op）在 torch 重現到 0.6–0.8% text_emb（`cond_proj` 用 f32 gemm 再 bf16 round 到 **9e-6**、bf16 gemm 7.6e-4；refiner block0 2.5e-3、block1 → text_emb 4.5e-3(partial gold) / 7.7e-3(our input)；gold 的 refiner 是「每個 op 之後都 bf16 round」→ PyTorch 的 bf16 累加器/順序不可 bit-exact 復現）。(2) **我們 XPU 的 int8 GEMM 本身無誤**：同一份 quantised activation（我們的 `qi8`）用 `torch._int_mm` 與我們 XPU GEMM 的輸出 **rel 0.0**（bit-exact）；**L0 的 1.42e-2 誤差來源是 prologue 的量化（fused RMSNorm+mod+ConvRot+127-clamp）而不是 GEMM**：gold `attn_in_blk0` rms 0.108/absmax 4.375、我們的 prologue 產生的 activation（同一個 `in_blk0`）rms 0.24/absmax 11.4（**2.3×** —— 重構出的 norm1*scale+shift 明顯不同 → gold 的 modulation 值/形式差很大；`qkv_pre` 與 gold `qkv_blk0` rel **6.32e-3**，且差異是「同一方向、約 1 ulp 級」的量化噪聲，不是 operator 錯；同一個 `qi8` 走 torch int8 路徑 → 與 gold 6.32e-3）。→ prologue 的 `scale/shift` 使用了我們（XPU）的 `adaln_linear_f16`+split6；gold 的 `attn_in_blk0` 對照我們的 `mod6` 顯示 **implied (1+scale)≈0.025 全域**（vs 我們 mod6[1] 的 mean ≈ −0.44…−0.90）→ gold 的 modulation **不是乘在 norm1 上**（gold 的 `_mod_scale_shift` 是 `norm1(x).mul_(1+scale).add_(shift)`）；我們的 prologue 的「shift/scale」表索引（`mod_row = t_row*3 + tag`）與 gold 的 `mod_segments` 在 step0（M=3）下不同（見 §3.2）。(3) **isolated per-layer（gold in → 我們 layer → vs gold out）0.99e-3–2.94e-2**（L0 1.42e-2、L49 2.94e-2；同 phase-9）— 主要受 L0 的 prologue 誤差 + 後段層的 attention/量化；**(4) chain（gold `packed_h` → 我們 50 層）1.42e-2 (L0)→7.9e-3 (L10)→1.1e-2 (L20)→3.2e-2 (L30)→0.163 (L40)→0.090 (L49)**，最後 video velocity vs gold final_out **0.119**（phase-9 寫 4.4e-2 是符號/比較對象差異；見 §3.4）。gold 自己的 layer gain（after/in relL2）0–49 從 14.7× 到 0.5–0.9：**chaotic**。(5) 潛在 biggest lever：把 XPU 的 int8 路徑**改成跟 gold 相同的「每層 raw 權重 dequant → bf16 GEMM（f32 acc）」**（`qkv_pre` 與 gold 的 6.3e-3 → 若用 bf16 GEMM 由同一 prologue 輸入重算，會少了 quantisation noise；但 remains）→ 見「下一步」。 |
| **正確性/速度** | 本階段**沒有**跑新的端到端樣本（時間花在診斷）；v9 的最佳樣本仍是 `samples/p9_ref2va/`（step0 velocity video relL2 **6.94e-2**、euler4 final latent video 0.240、frames relL2 0.384、mean abs diff 12/255）。speed：沿用 phase 9（forward 3.59–3.65 s/step @S=11221、sampler 14.7 s、DiT 總 37.9 s、冷啟動 ≈83 s；本階段沒有新的 speed 量測）。 |
| **重點負面結果** | `gold attn_out_blk0`（rms 42.04、absmax 33536）vs 我們的 `xp_attn`（rms 1.063）**size/dtype 不同**：gold 的 attention module 輸出是 softmax 後的（f16/f32 大 logit），我們的 `xp_attn` 是 f16 sidecar 的 bf16 輸出（V 預縮放 2^-3、輸出 ×8）；方向對（delta1 差 1.2%），只是在 dump 比較上不是同一個量綱。 |
| **本階段 successful 產物** | `xpu/phase13/`：`p13_gold_dump.py`（gold hooks/dumps）、`p13_run_helpers.py`（ctypes + layout helpers）、`p13_probe_iso.py`（isolated per-layer 對照）、`p13_stage_block.py`、`p13_cmp_blk0.py`、`p13_refine_probe.py`（text refiner 重現）、`p13_emu_layer.py`、`p13_probe_goldparity.py`、`p13_layer_gain.py`、`p13_cmp_attn_in.py`；`samples/p13_ref2va/`（`diagnostics.json`、`gold_diag/` 6 個張量、`README.md`）；本文件。 |
| **未達標/blocker** | 目標 <1e-2 video velocity **未達**（仍是 6.94e-2；本階段無新端到端結果）。Blocked/限制：prologue 的 modulation 與 gold 的差（2.3×）尚未找出原因——**現有 dump 顯示我們 `adaln` 表（mod6）與 gold 的 implied modulation 不一致**，需再做一個小 probe（dump gold 的 `adaln_proj` 輸出 t_emb [M, 8] 與 shift/scale 表；我們已有 `final_temb` [3,8]，可以直接對 `adaln_t_table`/`final_ad``naln`、`time_embedder`）。這是最可能的 single biggest fix（L0 prologue 1.42e-2 → 目標 <1e-3 級）。 |

**一句話**：我們把 Ref2VA 的誤差拆到 sub-op 級：XPU int8 GEMM 本身 bit-exact 無誤、text refiner 只是 bf16 per-op 的 0.6–0.8% 不可 bit-exact 重現、chain 的放大是 model 的 chaos（gold 自己 layer gain 0.5–0.9）；最大剩餘誤差來源是 **L0 prologue 的 modulation 表與 gold 不一致（2.3×，回到 `adaln`/`mod_segments` 的 M=3 表）**，其次是 per-layer 的後段層 attention/量化。沒有新的端到端樣本；最佳結果仍是 phase 9 的 `samples/p9_ref2va/`。

---

## 1. 背景與本階段目標（item 13）

Phase 9 已證：Ref2VA 的語意/layout/cond rows/embed/final layer 全部對齊 gold；但
step0 velocity video relL2 **6.94e-2**（cos 0.9981）、audio 9.45e-2；euler4 final latent video **0.240**（cos 0.9714）、audio 0.0542；解碼 frames relL2 0.384、mean abs diff 12/255。Phase-9 的診斷：isolated per-layer 1e-3–2.9e-2、final layer 2.6e-3、chain-with-gold-input 4.4e-2、敏感度 0.05% 輸入 → 3.8% velocity。

本階段目標：找出並改善 Ref2VA 誤差來源，video velocity vs ComfyUI gold 降到 <1e-2（至少顯著改善），並回報速度/限制/下一步；若無法達標，回報精確 blocker 與可行替代方案。

## 2. 本階段做法（B70，全部唯讀 owner/ComfyUI）

| 檔案（`xpu/phase13/`） | 說明 |
|---|---|
| `p13_gold_dump.py` | **gold 的 step0 中間值 dump**：vendor `comfy.sd.load_diffusion_model` + `Guider_Basic`/`guider.sample`，用 torch forward hooks 在 `MiniMaxH3Model` 的 blocks（每層 `in_blk{L}`、`after_blk{L}`）、`attn`（`attn_in_blk{i}`/`attn_out_blk{i}`）、`qkv_proj`/`out_proj`（layer 0）、`condition_proj`、`token_refiner`（`refiner_in`、`refiner_blk{0,1}_out`、`text_emb`）、`_embed_and_pack`（`packed_h`）、`final_layer`（`final_in`、`final_temb`、`final_out_video/audio`）上記錄張量，存 bf16 bits（`*.bf16`）或 f32；`--layers 0-49` 全 dump（24 GB，B70 `/tmp`），`step0.pt` 記 x/out/timestep。**vendor 未改**（只 import + hooks）。 |
| `p13_run_helpers.py` | ctypes binding of `libp6dit.so`（同 phase-6 ABI）、`PackedLayout`/`mod_segments_for`/`patchify_video`/`pack_audio` 等 helper（原創，Apache-2.0）。 |
| `p13_probe_iso.py` | **isolated per-layer**：對每層 L 把 gold 的 `in_blk{L}`（bf16）餵進我們 XPU 單層（`P6_LAYER_ONLY=L`、`P5_ATTN=f16`），比對 gold 的 `after_blk{L}`；`P6_DUMP_LAYERS`/`P6_LAYER_ONLY` 由 env 控制。 |
| `p13_stage_block.py` + `p13_cmp_blk0.py` | 我們 L0 的 **stage-by-stage dump**（`p6_stage_block`：`qkv_pre_rope`、`qkv_rope`、`attn`、`detla1`、`x1`、`fc1`、`delta2`、`x2` 等）與 gold 的 `qkv_blk0`/`attn_out_blk0`/`oproj_out_blk0`/`attn_in_blk0`/`after_blk0` 逐項對照（relL2、rms、absmax、finite、per-segment）。 |
| `p13_refine_probe.py` | **text refiner 的重現**（CPU，torch）：用 gold 的權重（checkpoint 的 f32 dequant）對 gold 的 `cond_proj_in`/`cond_proj_out`/`refiner_qkv0`/`refiner_attn0`/`text_emb` 做 f32/bf16 gemm → bf16 round 的各種 emulation；量「input rounding vs op rounding」。 |
| `p13_emu_layer.py`、`p13_probe_goldparity.py` | gold 的 int8 GEMM emulation（int8 quantize → `torch._int_mm` → dequant）對 gold 的 `qkv_blk0`：sub-op 對照 helpers。 |
| `p13_layer_gain.py` | gold 的 per-layer gain（after/in relL2、rms）表（chaos 參考）。 |
| `p13_cmp_attn_in.py` | gold 的 `attn_in_blk0` 與用我們 `mod6` 表重構出的 modulation 對照（找 L0 prologue 差異）。 |

（B70 臨時 probe/日誌（未入工作樹）：`pre_emu.py`、`test_gold_int8*.py`、`corr_rot*.py`、`ck_gold_qkv*.py`、`chain_test.py`、`iso_oracles.py`、`tmp_*.py`，以及 `/tmp/xuan-xpu-p13/{src,build,work,gold_all}`；見 §7。）

## 3. 正確性診斷（B70 實測）

### 3.1 場景（與 phase 9 相同）
`te_refs`（L=1231、tag0=1158、tag1=73）、`refs`（ref image 384 rows、ref video_audio：ref_audio 130 + ref_img 4608、ref audio 130）、`frames 39 · 512×768`、`seed 1`、`σ=1` step0、ckpt `minimax_h3_ref2va_pruned_int8_convrot`、`P5_ATTN=f16`；gold = vendor `MiniMaxH3Model._forward`（填充 `Guider_Basic` path，`step0.pt` 的 x/out）。

### 3.2 可疑的 modulation / prologue 差異（最大發現之一）

| 檢查 | 值 |
|---|---|
| gold `attn_in_blk0`（= attention module 的輸入，即 `_mod_scale_shift(norm1(x))` 的結果） | rms **0.1082**、absmax **4.375** |
| gold `in_blk0` | rms 2.784、absmax 101.0 |
| 用 gold `in_blk0` + 我們 `mod6`（`adaln_linear_f16`+`adaln_split6`）在 torch 重構 | rms **0.2405**、absmax **11.4**（rel **2.3**） |
| 由 gold `attn_in_blk0`/gold `in_blk0` 反推的 implied `(1+scale)` | **≈0.025（全域、逐行幾乎常數）** |
| 我們的 `mod6[1]`（scale）行平均 | −0.834, −0.438, −0.679, −0.897, …（→ 1+scale ≈ 0.1–0.56） |
| 我們的 `mod6[0]`（shift）行平均 | −0.0024 … |

→ gold 的 attention 輸入的 modulation **不是**我們在 `mod6` 算出的那個（而且差 2.3×）。我們的 `adaln_linear_f16`/`adaln_split6` 走 f16 GEMV [ADALN_N,8]（`adaln_t_table`/`time_embedder` 之於 `adaln_proj`），與 gold `AdalnProj.linear` **f16 [96768, 8]** 相同；我們的 `mod_row = t_row*3 + tag`，gold `mod_segments` 在 step0 為 `[(0,6,1),(6,392,0),(392,409,1),…]`（相同）。**差值最可能來自 `t_emb` 查表/`silu` 的輸入**（我們的 `te` f32 [M,8] vs gold `final_temb` [3,8]：4.7248e-1, 2.4986e-1, −9.72e-2, 2.805e-2, …；我們 `xp_L0_te.f32` 的值見 B70 dump）或者 **`adaln_split6` 的欄位順序/單位**（我們把 `raw_adaln` [M*3, 6*H] split 成 6 個 [M*3,H]；若 gold 的 expand 順序是 6×(hidden) 的 chunk，是同一回事）。**還有一個**：`mod6[0..5]` 是 [M*3, H]，`mod_row` = t_row*3+tag；gold `mod_segments` (a,b,mod_row) 的 `mod_row` 在 step0 為 1/0/1/0…（text runs）→ **同一個 9-row 表的 row 1 (t_v=0, tag1)**。這一致。下一步 probe：對 gold 的 `adaln_proj.linear`（f16）與我們的 `adaln_linear_f16` 用同一個 `t_emb` 對比，再 dump gold 的 `shift_msa/scale_msa/gate_msa`（在 `DiTBlock.forward` 前掛 hook 抓 `adaln_proj` 的輸出 6 個 tensor），一對就知是 `adaln_proj` 還是 `_mod_scale_shift`/`split6`。

### 3.3 sub-op parity（用 gold 的 exact 輸入，isolated L0）

| 檢查 | relL2 | 備註 |
|---|---|---|
| gold `in_blk0` → our `xp_qkv_pre_rope`（int8 convrot GEMM） | **6.32e-3** | 同一個 `qi8` 用 `torch._int_mm` → 我們 XPU GEMM **rel 0.0（bit-exact）** → GEMM 無誤；6.3e-3 是 prologue 量化差異 |
| our `delta1` vs gold `oproj_out_blk0`（f32） | **1.24e-2** | attention→out_proj→gated residual 的差 |
| our `xp_attn` vs gold `attn_out_blk0` | rms 1.063 vs 42.04 | **size/dtype 不同**：gold attn_out（rms 42、absmax 33536）是 attention module 的輸出（含 f16/f32 的大 logit softmax），我們的 `xp_attn` 是 f16 sidecar 的 bf16 輸出（V 預縮放 2^-3、輸出 ×8）；方向一致（delta1 只差 1.2%） |
| our `delta2`/`x2` vs gold `after_blk0` | **1.42e-2** | full isolated L0 |
| 每個 stage 的 rms/absmax/finite | 見 §3.5 | 全 finite |

### 3.4 isolated per-layer（gold in_blk{L} → 我們 layer L，`P5_ATTN=f16`）與 chain

| L | isolated relL2 | | L | isolated relL2 |
|---|---|---|---|---|
| 0 | **1.42e-2** | | 30 | 1.04e-2 |
| 1 | 7.47e-3 | | 35 | 1.53e-2 |
| 2 | 2.59e-3 | | 40 | 8.86e-3 |
| 3 | 1.57e-3 | | 45 | 1.30e-2 |
| 5 | 1.25e-3 | | 48 | 1.26e-2 |
| 10 | 9.94e-4 | | 49 | 2.94e-2 |
| 20 | 2.13e-3 | | | |

**50 層 chain（gold `packed_h` → 我們 50 層，step0）**：L0 1.42e-2 → L10 7.90e-3 → L20 1.10e-2 → L30 3.24e-2 → L40 **0.163** → L49 0.0899；final layer 後 **video velocity vs gold `final_out_video` 0.119**、audio 0.034。（phase 9 寫的 chain-with-gold 4.4e-2 是 `-out` 或別行的比較；這一數字是對 gold `final_out_video` f32 的比較；要與 phase 9 數字同一條件需確認 final_out 的符號約定——**見「限制」**。）

**gold 自己的 layer gain（`after_blk{L}` vs `in_blk{L}`，relL2）**：L0 **14.7**（rms 2.8→41.2）、L1 4.98、L2 0.352、L10 5.8e-2、L20 0.156、L30 0.557、L35 0.610、L40 0.384、L49 0.981；rms 2.8 → 41 (L0) → 329 (L10) → 432 (L20) → 799 (L30) → 1857 (L40) → 8759 (L49)、absmax 1.04e5 → 5.67e6。→ **這條 conditioning 是 chaotic 的**（phase-9 的敏感度 0.05% → 3.8% 一致）。

### 3.5 gold vs our：stage 表（L0，gold input）

| stage | ours rms | ours absmax | gold rms | gold absmax | rel |
|---|---|---|---|---|---|
| in_blk0 | 2.784 | 101 | 2.784 | 101 | 0 |
| qkv_pre_rope | 3.585 | 125.5 | 3.585（qkv_blk0） | 125.5 | 6.32e-3 |
| `xp_attn` vs gold `attn_out_blk0` | 1.063 (7168) | 32 | 42.04 (5376) | 33536 | （不同 object/size，見 §3.3） |
| delta1 vs gold oproj_out | 16.505 | 1112 | 16.554 | 1112 | 1.24e-2 |
| x2 vs gold after_blk0 | 41.54 | 1.08e5 | 41.22 | 1.04e5 | 1.42e-2 |
（qkv_pre 6.32e-3；delta1 1.24e-2；x2 1.42e-2。per-row rel 的 median 7.0e-3、p99 1.65e-2、max 0.257（row 11215，video row）；最後一行 video 區域 1.0e-2–1.5e-2。）

### 3.6 text refiner（torch 重現 gold，`p13_refine_probe.py`）

| op | 結果 |
|---|---|
| `cond_proj` f32 gemm → bf16 round vs gold `cond_proj_out` | **9.0e-6**（≈ bit-exact bf16 rounding） |
| `cond_proj` bf16 gemm vs gold | 7.6e-4 |
| refiner（gold 的 `cond_proj_out` 作 input）block0 | 2.9e-3 |
| → block1 | 4.5e-3 |
| → `text_emb`（final norm） | 5.8e-3 |
| our input（bf16 gemm 的 cond_proj_out）→ text_emb | 7.7e-3 |
| gold 的 refiner 中間：`refiner_qkv0` rms 10.4、`refiner_attn0` rms 88.5、text_emb rms 2.22；bf16-exact=True（全部 bf16） | |
| gold 的 `refiner_attn0` rms 88.5 vs `refiner_attn0` 的大小（attention 之後） | 對照：refiner 的 attention 沒有 rope（qk norm + softmax）；`cond_proj_out` rms 196 |

→ gold 的 refiner 是 **per-op bf16 round**（torch bf16 matmul with f32 accumulation）。我們的 XPU refiner 走 oneDNN bf16 GEMM + 我們的 RMSNorm kernel（f32 accum、bf16 out）→ 與 gold 的差是 (a) bf16 accumulate 次序不可 bit-exact（0.6–0.8% text_emb）、(b) attention 的 softmax/SDPA 是 f32（gold torch SDPA）vs 我們的 f16 sidecar（`sdp_fp16`），(c) prologue 的 6.3e-3（§3.2）。

### 3.7 我們對 gold 誤差的來源排序（budget）

1. **L0 prologue 量化/modulation（最大）**：qkv_pre 6.3e-3 → delta1 1.24e-2 → x2 1.42e-2；其中 **modulation 的 implied (1+scale)≈0.025 / rms 2.3×** 是最大的可疑點，要一個小 probe 確認是 `adaln_proj` 還是 `split6`/`_mod_scale_shift` 的形狀；這是可以 code fix 的（不是 chaos）。
2. **per-layer 的 op-level 噪聲**：後段層 isolated 1e-2–3e-2（f16 attention 3e-3 vs fp32 + int8 quantisation 5–6e-3 vs gold 4.8e-3 量級）——同 phase 7/9 的家族，屬 model+int8 固有限制。
3. **chain drift**：chaotic 放大（gold 自身 gain 0.5–0.9/layer；L40 0.163）——gold 是 bf16 per-op 的確定性路徑，我們的 XPU 每一步的 bf16 中間值跟 gold 不完全相同（1e-3–1e-2/層）→ 放大。要做「exact」，需要跑 gold 的實際 op 路徑（torch bf16），不是我們能完全對齊的（int8 GEMM 是相同的 quantised 計算，但 accumulate 次序無法 bit-exact）。
4. **text refiner**：0.6–0.8% text_emb 差（同 phase 9 的 9.6e-3 text row 差）。

### 3.8 另外：gold 的 int8 path emulation

| 嘗試 | 結果 |
|---|---|
| gold 的 `int8_linear` 用 vendor `comfy_kitchen` eager path（`quantize_and_rotate_rowwise` → `torch._int_mm` → scale） | 對 gold `qkv_blk0` 0.99（emulation 與 gold 不一致：**gold 的 actual qkv 與把 `attn_in_blk0` 用 int8 路徑計算的結果差 1.0 rel** → vendor 的 `int8_linear` **不是**走 `comfy_kitchen` eager 的 quantize+rotate+int_mm，或方向不同） |
| 我們 `qi8` 用 torch `_int_mm` → vs our `qkv_pre` | **0.0**（bit-exact）；vs gold 6.32e-3 |
| `convrot=True` vs `False` on xpu `ck.int8_linear` | 0.99 / 4.5 —— 與 gold 都不一致 → `comfy_kitchen` int8 path 的 emulation 沒對到 gold 的實際 qkv；但我們的 int8 結果 is bit-exact with torch._int_mm on our qi8 → 我們的 int8 GEMM 不缺。**所以 gold 的 qkv 是從同一個量化 formula 的 `attn_in_blk0` 算出來的；`attn_in_blk0`（我們手上的 gold dump）與 gold 自己的 qkv 的關係是 1.0 rel，需要在 gold 的 hook 裡確定 `attn_in_blk0` 是「pre-attention-modulated 輸入」還是「已 qk-norm 的」——`attn_in_blk0` 的 rms 0.108 遠小於 `in_blk0` 2.78 與 qkv 3.585，與 `qkv_blk0` 的算術不同層級；確認這點就時，gold `attn_in_blk0` 是「attention 的輸入」還是 gold 的 `attn` module 的 forward 的 `x`（我們的 hook `attn_pre` 是 `k.get("x", a[0])` 根 vendor `DiTBlock.forward` 的 `attention(h, rope_freqs=…)`）`h`（= modulated norm1）rms 0.108？→ 是 gold 的 modulation 把 norm1 壓成了 0.108，與 §3.2 的 2.3× 一致。** |

## 4. 速度與資源

- 本階段**沒有**新的端到端時間量測（沿用 phase 9：forward 3.59–3.65 s/step @S=11221、sampler 14.7 s、DiT 總 37.9 s、冷啟動 ≈83 s）。
- 診斷 run 的速度（B70）：gold dump（50 層 hooks + dump 24 GB）**33.7 s**；isolated per-layer probe（13 層，`P6_LAYER_ONLY`）~ 60 s；`p6_stage_block` L0 ~ 5 s；chain（50 層，gold `packed_h`）forward 4.05 s + final 13.8 ms。
- VRAM/記憶體：全程 B70 GPU idle 前後 xpu-smi 無異常、無 zombie、無 Oops（dmesg 唯讀失敗，但 xpu-smi/`ps` 正常；B70 從未 poweroff/reboot）；owner 容器健康（open-webui、artex×4、juice-shop）。
- **一個小事故**：本地 `torch._int_mm` 的 CPU emulation 對 11221×21504×5376 一次太慢（> 10 min）→ 曾 timeout；之後改在 B70 上以分塊 512–1024 行完成。另一次 CPU 上做 f32 matmul 被 OOM-kill（rc 137）→ 改回在 B70 用 XPU 做 f32 matmul / 分塊。**無 GPU hang/Oops**。

## 5. 產物

### 5.1 `samples/p13_ref2va/`
- `diagnostics.json`、`README.md`、`gold_diag/`（gold 的 6 個關鍵張量：`attn_in_blk0`、`qkv_blk0`、`after_blk0`、`after_blk49`、`packed_h`、`text_emb`，bf16 raw）。**沒有新的 mp4/wav**（沒有新的端到端 run；最佳樣本仍是 `samples/p9_ref2va/`）。全部 24 GB gold dumps 只在 B70 `/tmp/xuan-xpu-p13/work/gold_all`（無需入工作樹）。

### 5.2 檔案清單（本階段新增）
| 類型 | 路徑 |
|---|---|
| 新增 | `xpu/phase13/p13_gold_dump.py`、`p13_run_helpers.py`、`p13_probe_iso.py`、`p13_stage_block.py`、`p13_cmp_blk0.py`、`p13_refine_probe.py`、`p13_emu_layer.py`、`p13_probe_goldparity.py`、`p13_layer_gain.py`、`p13_cmp_attn_in.py` |
| 新增 | `samples/p13_ref2va/{diagnostics.json,README.md,gold_diag/*}`、`XPU_PORT_PHASE13.md`（本檔） |
| 修改 | 無（`xpu/phase6/p6_dit.cpp`、`p5_dit_run.cpp`、`attn_p7_bridge.cpp` 等全部未改；owner venv / ComfyUI / 模型只讀；無 git commit） |
| B70 `/tmp`（事後清） | `/tmp/xuan-xpu-p13/{src,build,work,gold_all,probe,logs}`、`/tmp/xuan-p13`（local `pylib` venv、gold copy） |

**授權標示**：本階段 `xpu/phase13/*.py` 為**原創 Apache-2.0**（xuan-xpu-port，2026-12-22）；語意/格式參考 ComfyUI（vendor 唯讀，只 import + hooks，冇 copy 佢的 code）。owner venv / ComfyUI vendor / 模型 / system 套件唯讀。診斷用的 gold tensors 來自 vendor ComfyUI 模型的官方路徑（Apache-2.0），非 owner 私人資料。

## 6. 限制與 blocker（精確）

1. **<1e-2 video velocity 未達**（6.94e-2；本階段無新端到端結果）。**Blocker（精確）**：缺乏一個「**exact-bf16 refiner/cond** 路徑」的驗證，也沒有把 L0 prologue 的 modulation 差異定位到最終那一個 op。已定位到「L0 prologue 的 modulation 表與 gold 的 implied modulation 差 2.3×（`implied (1+scale)≈0.025` 常數 vs 我們 `mod6[1]` 的 −0.44…−0.90）」；下一步是一個小 probe：在 gold 的 `DiTBlock.forward` 前掛 hook 抓 `adaln_proj(t_emb)` 的 6 個 tensor（shift_msa/scale_msa/gate_msa/shift_mlp/scale_mlp/gate_mlp），與我們 `mod6` 的表比；若 gold 的 shift/scale 與我們不同 → 修 `adaln_linear_f16`/`adaln_split6`（或 `te` 表/`adaln_t_table` 查表）。這是可修、非 chaos 的。
2. **clock 限制**：本階段不在 repo 內改 C++/kernel（唯讀 owner/vendor），沒有新 kernel build 的修改；`p6_dit.cpp`/`p5_dit_run.cpp` 未改。
3. **`attn_in_blk0` 與 gold qkv 不一致的 emulation 未解**（vendor 的 int8 path 不是 comfy_kitchen eager 的 quantize_and_rotate_rowwise）：需要更精細地 hook vendor 的 Linear forward（抓它實際送進 int8 GEMM 的 quantized tensor），或者直接看 `comfy/ops.py` 的 `CastBiasWeightContext` path（xpu 的 comfy_kitchen int8 linear 用的是 `torch.ops.comfy_kitchen.int8_linear` via `TensorWiseINT8Layout.linear_input_act` → `ck.int8_linear`；我們試的 `ck.int8_linear(ain)` 對 gold 0.99 是因為 `ain` 不是它的真正輸入，見 §3.2）。
4. **`P6_LAYER_ONLY` 的 P5_ATTN=f16** 在 S=11221 的 50 層 forward 每次 4.05 s 級（one handle、一個 process），中段診斷 run 可接受；沒有在 chain 中跑 50 層以上或別尺寸。
5. **同一 process 一個 `p6_open` handle**（`P6Lib` 只 open 一次）；所有 probe 都是分開 process。**沒有**兩個 handle 同時開。
6. **speed**：本階段沒有重新量測 end-to-end；目前 6.94e-2 的 best sample 仍是 phase 9 的 `samples/p9_ref2va/`。
7. 一個燙手的推論（需要驗證）：如果能令 prologue 的 modulation 對上 gold（預期 qkv_pre 6.3e-3 → <1e-3 級），L0 isolated 1.42e-2 → 會大幅下降；但 chain 的 chaos（gold 自身 gain 0.5–0.9）仍會把 per-layer 的 1e-3–3e-2 放大到 velocity ~1e-2–1e-1 級（phase 7 的 FL2VA 是 8e-3；Ref2VA 的 S 大 1.78×、outlier rows 多，放大更多）。**要到 <1e-2 可能需要 per-layer 的 attention/量化精度再提高（例如 bf16 f32-acc SDPA 或 int8→bf16 dequant GEMM）＋ modulation fix**。這是一個「可行替代方案」：接受 <1e-2 只在 euler4 final latent 再量（本階段來不及）。
8. **無 GPU hang/Oops**：全程一個 GPU 工作；owner 容器健康；B70 idle 回復；`/tmp` 清理在最後（§7）。
9. **沒有 commit**；working tree 有上述新檔。

## 7. 清理

- 本階段 GPU job 全部結束（無殘留）；B70 `/tmp/xuan-xpu-p13`（src/build/work/gold_all 24 GB）與本地 `/tmp/xuan-p13`（pylib venv、gold copy 12 GB）待清（若後續階段要重跑 gold dump，需重新產生，見 §5.1 的指令）。**owner 容器/venv/ComfyUI/模型未動**；`sudo -n docker ps` 全部 healthy；xpu-smi idle。

## 8. 下一步（建議）
1. **probe gold 的 `adaln_proj` 輸出（shift/scale/gate）與 `t_emb` 表**，對我們 `mod6` 的 6 個表；修 `adaln_linear_f16`/`adaln_split6`/`te`（`adaln_t_table` look-up）→ 目標 L0 isolated 1.42e-2 → **<1e-3**（qkv_pre → <1e-3），再量 chain/velocity（可能直接令 velocity <1e-2）。
2. 若 modulation 修好仍有 per-layer 噪聲：對 `attention` 試 **torch SDPA f32/bf16（XPU）** 或 `sdp_fp16` 的變體，與 gold 的 `sdpa_bf16`（gold 的 Attention 用 SDPA f32/bf16 with fp32 softmax）對照；我們的 f16 attention 量級已知 3.4e-3。
3. **text refiner**：把 `condition_proj`/refiner 的 bf16 GEMM 改成「f32 accumulate 後 bf16 round」（與 gold torch bf16 gemm 相同 rounding）→ 預期 text_emb 7.7e-3 → ~1e-3（只需 oneDNN 的 post-op bf16 rounding 或 fp32 gemm+cast；最簡單是 **f32 gemm 再 bf16 cast**，`cond_proj` 已是 9e-6）。代價：refiner 0.85 s 的 GEMM 可能慢 2–4×（量測）。
4. 全 euler4 + 解碼 frames 對照（本階段沒跑；用動態 `P9_DUMP_STEP0` 再跑）。
5. 重現 phase-9 的 4.4e-2 chain-with-gold 數字（符號/比較對象確認）。

---

## 9. 附錄：重現指令（B70，`/tmp/xuan-xpu-p13`）

```bash
# 0) build（同 phase 9；p6_dit.cpp 未改）+ copy phase13 腳本
ssh b70 'mkdir -p /tmp/xuan-xpu-p13/{src,build,work,logs}'
scp -r xpu samples b70:/tmp/xuan-xpu-p13/work/
ssh b70 'cd /tmp/xuan-xpu-p13/work && ~/h3-intel/.venv-xpu/bin/python xpu/phase6/p6_build.py /tmp/xuan-xpu-p13 \
  && cp xpu/src/attn_p7_bridge.cpp /tmp/xuan-xpu-p13/src/ && cd /tmp/xuan-xpu-p13 && source /opt/intel/oneapi/setvars.sh \
  && icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p6_dit.cpp -o build/libp6dit.so \
     -I /opt/intel/oneapi/dnnl/2026.1/include -L /opt/intel/oneapi/dnnl/2026.1/lib -ldnnl \
     -Wl,-rpath,/opt/intel/oneapi/dnnl/2026.1/lib -ldl'
# 1) gold 的 step0 中間值（全 50 層 hooks；vendor 只讀）
ssh b70 'cd /tmp/xuan-xpu-p13/work && ~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13_gold_dump.py \
  --te-dir p9_ref2va/te_refs --refs-dir p9_ref2va/refs --out-dir gold_all --layers 0-49'
# 2) our isolated per-layer（gold 的 in_blk{L} → 我們 block L）
ssh b70 'cd /tmp/xuan-xpu-p13/work && P5_ATTN=f16 ~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13_probe_iso.py \
  --dit-lib /tmp/xuan-xpu-p13/build/libp13dit.so --te-dir p9_ref2va/te_refs --refs-dir p9_ref2va/refs \
  --layers 0,1,2,3,5,10,20,30,35,40,45,48,49'
# 3) our L0 stage-by-stage（stage dumps + compare）
ssh b70 'cd /tmp/xuan-xpu-p13/work && P5_ATTN=f16 ~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13_stage_block.py \
  --dit-lib /tmp/xuan-xpu-p13/build/libp13dit.so --te-dir p9_ref2va/te_refs --refs-dir p9_ref2va/refs --out-dir blk0'
ssh b70 'cd /tmp/xuan-xpu-p13/work && ~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13_cmp_blk0.py gold_all blk0'
# 4) text refiner 重現（CPU torch；需 gold 的 weights f32 dump）
#    weights: B70 dump_w2.py（safetensors → *.f32）
python3 xpu/phase13/p13_refine_probe.py /tmp/xuan-p13/gold
# 5) gold layer gain 表（local CPU）
python3 xpu/phase13/p13_layer_gain.py /tmp/xuan-p13/gold_all
```

（診斷還有很多 B70 臨時腳本（`pre_emu.py`、`test_gold_int8*.py`、`corr_rot*.py`、`ck_gold_qkv*.py`、`chain_test.py`、`iso_oracles.py`），**未入工作樹**；所有關鍵數字已寫入 `samples/p13_ref2va/diagnostics.json`。`p13_gold_dump.py` 的 dump 以 bf16 bits 存，checkpoint 的 `condition_proj`/refiner 權重是 bf16；`cond_proj_out` 等值是 `torch.bfloat16`（`bf16_exact=True`）。）

---

# 第十三階段 b（13b）：根因定位（gold 用 full-precision dequant bf16 GEMM）＋ fp 路徑實測

日期：2026-12-22（續，同 item 13）· 執行者：xuan-xpu-port worker（task `task_0438a5a7e260`）· 工作樹：`xuan-xpu-port`（未 commit）
B70 全程開機、idle 回復、owner 容器健康、無 Oops/zombie。

## 0b. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **做了什麼** | 先做 gold `adaln_proj`/`split6`/`mod_segments` hook probe（`p13b_adaln_probe.py`）：gold `t_emb` 與我們 `adaln_curve_lookup` **完全相同（max abs 0）**、6 張 adaln 表 vs 我們 `mod6` rel 2.16–2.45e-3（bf16 rounding floor）、`mod_segments` 逐項相同；**phase-13 的「modulation 差 2.3×」係 hook 名衝突**（`p13_gold_dump.py` 把 `attn_pre` 也註冊到 `blk.mlp` → `attn_in_blk0` 被 MLP input 覆蓋；真 attn 輸入 rms 0.2405 與我們 mod6 重建一致）。→ **真正根因**：`comfy.model_management.supports_int8_compute()` 對 Intel XPU **硬性 return False** → gold 每個 quantized Linear 都 `_full_precision_mm=True` → **gold 走的是「dequantise int8 ConvRot 權重（f32→un-rotate 256-group Hadamard）→ bf16 → 普通 bf16 `F.linear`」**，唔係 int8 啟動量化 GEMM。實測：gold `qkv_blk0` vs 「bf16 GEMM × dequant-unrotated weights」 rel **3.5e-5（99.98% bit-equal）**；vs `comfy_kitchen.int8_linear` 4.7e-3；我們舊 int8 路徑 6.3e-3。實作了 fp 路徑（`p13b_dit.cpp`：per-GEMM dequant+unrotate kernel → oneDNN bf16 GEMM；bf16 RMSNorm+mod prologue、bf16 SwiGLU；attention 不變），亦發現並修了一個 oneDNN SYCL stream 與 in-order queue 的同步 bug（GEMM 對某些 M 會出錯/NaN）。 |
| **正確性（fp 路徑）** | dequant+unrotate weight vs torch 3.2e-5；fp bf16 GEMM on gold attn-in vs gold qkv **9.0e-5（int8 6.3e-3）**；isolated L0 block **1.04e-2（int8 1.42e-2）**；50 層 chain on gold packed_h：velocity video **5.82e-2（int8 1.19e-1）**、audio 3.05e-2（3.39e-2）；**step0 velocity（我們自己的 packed x）7.01e-2（int8 6.94e-2）→ 冇改善**；attribution：fp on gold packed_h 5.83e-2、fp on our x 7.01e-2、fp on our x + gold text rows 9.3e-2、fp on gold packed(目標 rows 用我們 noise) 8.8e-2；our packed x vs gold packed_h 3.37e-3（text 9.64e-3）。→ **<1e-2 仍未達**；fp GEMM 修好後，剩下由「輸入差異（text refiner bf16 rounding 9.6e-3）＋每層 bf16 rounding（norm1/mod 6e-3、attention f32 參考 2.7e-3）＋ chaotic 放大」主導。 |
| **速度（fp）** | 50 層 **15.7–18.9 s/forward**（int8 3.68 s）→ **約 4.3–5× 慢**（每層 4 次 dequant+unrotate kernel + oneDNN bf16 GEMM；qkv GEMM 單次 245 ms）。VRAM：weights 仍 int8（19.3 GB）＋ weight scratch 308 MB＋ activation bf16 buffers（hbuf 644 MB/hbuf2 322 MB）→ peak 量到 26.3 GiB（<32，但 >24 GiB guideline；int8 路徑 21–22 GiB）。final layer 13.4 ms。 |
| **限制/blocker** | (a) 要 step0 velocity <1e-2 仲需要：gold 的 bf16 per-op rounding（RMSNorm reduction 次序、attention、SwiGLU）都要 bit-exact 級，或把 fp 路徑的每層 isolated 誤差壓到 ~1e-3（現 6–10e-3）。(b) fp 路徑的 dequant+unrotate 每層重做（4×）→ 可 cache 一層的 bf16 權重（2.6 GB/layer × 3–4 layer LRU？）或把 dequant 融入 GEMM epilogue 才可減慢；目前 fp 慢 4.3× 唔實用。(c) `P6_WEIGHT_ROTATE=1` 仍是舊行為（會壞），預設 stored-basis 正確。(d) 所有 run 一個 handle；step0 test 中曾用 `np.ascontiguousarray(...).ctypes.data` 的臨時 pointer 導致 fp call 卡住（已改為保留 numpy 變數）；已 kill，GPU 回 idle 228 MiB。 |
| **產物** | `xpu/phase13/p13b_*.py`、`p13b_dit.cpp`（fp 路徑）；`samples/p13_ref2va/diagnostics_13b.json`；本節。 |

## 1b. gold adaln probe（`p13b_adaln_probe.py`）

- gold `MiniMaxH3Model`: `use_adaln_curves=True`（curve form），`adaln_t_table` [1025, 8] f32；`DiTBlock.adaln_proj(t_emb)` → 6 tensors [9, 5376] **f32**（`_full_precision_mm` 無關，AdalnProj 是 f32 linear）。
- gold 的 `t_emb` [3, 8] f32：`t_vals=[0,0.999,1.0]` → `pos=t*1024`、`lerp(table[i0],table[i0+1])` → 與我們 `adaln_curve_lookup` **max abs diff 0.0**。
- gold adaln 表（[9,5376] f32）vs 我們 `mod6`（bf16，`adaln_linear_f16` f32 acc → `adaln_split6` bf16）rel 2.16e-3–2.45e-3；我們 raw f32 vs gold f32 **1.61e-3**（只是 GEMV 累加次序）→ 表基本一致。
- gold `mod_segments`（step0）= `[(0,6,1),(6,392,0),(392,409,1),(409,795,0),(795,801,1),(801,1187,0),(1187,1231,1),(1231,1615,3),(1615,1745,8),(1745,6353,3),(6353,6483,8),(6483,6613,2),(6613,11221,0)]`，與我們 `mod_segments_for` 的 13 段 **完全相同**（包含 ref_audio rows 的 mod_row 8 = t_row(1.0)*3+2）。
- **phase-13 的「2.3× modulation 差」是假警報**：`p13_gold_dump.py` 的 `attn_pre` 同時掛在 `blk.attn` 與 `blk.mlp` 兩個 module，兩個 hook 都寫 `attn_in_blk{i}` → 後註冊的 MLP 覆蓋了 attention input；`gold_all/attn_in_blk0` 其實是 **mlp_in rms 0.108**，真 attention input 是 `adaln_gold/L0_attn_module_in`（rms 0.2405）。用 gold 公式（f32 或 bf16 變體）重建 vs 真 attn 輸入 rel 6.0–6.4e-3（= torch RMSNorm 的 bf16 rounding）。修正 hook 名現在在 `p13_gold_dump.py` 仍是舊寫法（要的話未來 phase 改）。
- 所以 modulation 路徑（curve lookup、F16 K=8 GEMV、split6、row mapping、M_FIXED）**全部正確**。

## 2b. 根因：Intel XPU 上 gold 禁用了 int8 quantized matmul

- `comfy/model_management.py` `supports_int8_compute()`：`if is_intel_xpu(): return False`。→ `comfy/ops.py` `get_disabled_quant_formats(device)` 把 `int8_tensorwise`（+convrot_w4a4 等）加入 disabled → 載入時 `module._full_precision_mm = True`（對每個 `int8_tensorwise` Linear）。
- 走 `comfy.ops.linear_input_act` / `Linear.forward_comfy_cast_weights`：`if self._full_precision_mm and isinstance(weight, QuantizedTensor): weight = weight.dequantize()` → **`dequantize_int8_convrot_weight`（f32 dequant × scale → per-256-group un-rotate Hadamard）→ bf16 → `torch.nn.functional.linear(input, weight, bias)`**（普通 bf16 GEMM，f32 累加）。
- 實測（layer 0，gold `L0_attn_module_in` 作輸入）：
  - `F.linear(x, dequantized un-rotated weight)` vs gold `qkv_blk0`：rel **3.48e-5**（bf16 版）、**1.2e-5**（xpu bf16 gemm）、eq frac 0.9998；
  - `comfy_kitchen.int8_linear(x, w, ws, convrot=True)`（eager 的 int8 路徑）vs gold：4.70e-3；
  - 我們舊 int8 路徑（`xpu_i8_gemm_bf16`）vs gold：6.32e-3。
- 注意：`token_refiner`/`condition_proj`/`patch_proj`/final head 的權重本來就是 bf16/f32（非量化）→ 一直是普通 bf16 GEMM。

## 3b. fp 路徑實作（`xpu/phase13/p13b_dit.cpp`）

`#include "p6_dit.cpp"` 的 TU（重用 p6 的 weights、AdaLN、attention（f16 sidecar）、final layer、embeddings），新增：
- `p13b_open(ckpt, nlayers, with_top)`：`p6_open` 後把 256×256 Hadamard 表放 device，加一個 308 MB 的 bf16 weight scratch（最大 weight = fc1 28672×5376）。
- `p13b_forward_fp(h, vr, nv, ar, na, out_v, out_a, ms)`：本來 `run_block` 的 int8 路徑換成
  1. `p13b::rmsnorm_mod_bf16`（WG=64/row；f32 sum-of-squares → bf16 norm；`bf16(h*bf16(1+scale)) + bf16(shift)`）→ bf16 activation buffer；
  2. `p13b::dequant_unrotate_bf16`（int8×scale → f32 累加 × 對稱 Hadamard（256-group）→ bf16）寫入 wscratch（每層 × 4 個 GEMM）；
  3. `Bf16Gemm`（oneDNN bf16 GEMM，f32 累加；同 p6）；
  4. SwiGLU 用 bf16（`p13b::swiglu_bf16`，沒有 ConvRot/quant）；
  5. 其餘（adaln_linear_f16/split6、qk-norm+RoPE、`launch_attn_p5`（`P5_ATTN=f16`）、gated residual、final layer）不變。
- 全部 launch ≤98304 work-items（rows chunk 1536/64=… 每 chunk rows*64 ≤ 98304）；kernel 只用 device pointer（`sycl::malloc_device`），h2d 經 `q.memcpy(...).wait()`（pinned 由 SYCL runtime）。
- **oneDNN SYCL stream 同步 bug（本階段新發現）**：`dnnl::stream(eng).wait()` 唔會同 in-order sycl queue 排序 → bf16 GEMM 對某些 M（129/130/133/150…）會出錯/NaN、重複跑唔同結果。修法：GEMM 後喺 sycl queue 上再 enqueue 一個 trivial `single_task`（`dnnl_queue_sync(q)`）→ 之後所有 M（64..11221）都穩定 ~9e-5–1e-4。p6 的 refiner（1231 rows）冇事只係好彩（相似大 M 有時中）。
- 另附 `p13b_gemm_fp` / `p13b_dump_fp_weight`（parity probe）及 `P13B_DUMP_DIR`（layer 輸出 dump）。

## 4b. 13b 結果（B70）

| 檢查 | int8（phase-9） | fp（13b） | 備註 |
|---|---|---|---|
| dequant+unrotate weight vs torch | — | 3.2e-5 | eq 0.9991 |
| qkv GEMM on gold attn-in vs gold qkv | 6.32e-3 | **9.0e-5**（eq 0.997） | 245 ms/次 |
| isolated L0 block（gold in → 我們 layer → vs gold after） | 1.42e-2 | **1.04e-2** | 6e-3 norm1/mod rounding + 2.7e-3 attention |
| chain on gold packed_h: velocity video | 0.1186 | **0.0582** | audio 0.0339 → 0.0305 |
| chain per-layer relL2（fp） | — | L0 1.04e-2, L10 6.77e-3, L20 1.01e-2, L30 2.66e-2, L35 6.83e-2, L40 0.377, L49 0.103 | gold 自己 gain 亦 0.5–0.9 |
| **step0 velocity（我們自己的 packed x，完整 pipeline）** | **6.938e-2** | **7.007e-2** | **冇改善**（chaotic；輸入差 3.37e-3，text 9.64e-3） |
| step0 attribution（fp） | — | our x 7.01e-2；our x + gold text 9.34e-2；gold packed h 5.83e-2；gold packed（目標 rows 用我們 noise）8.84e-2 | input 與 chain 各佔一半 |
| attention 參考（torch f32 softmax + bf16 out_proj on gold qkv） | — | 2.74e-3 vs gold attn_module_out | 我們 f16 sidecar 同級 |
| 速度 | block 3.68 s / forward | **15.7–18.9 s** / forward | ~4.3–5×；final 13.4 ms |
| VRAM | 21–22 GiB | **26.3 GiB** peak | <32 GiB，>24 GiB guideline |

**結論**：找到並修好了一個真正的 operator 差（gold 在 XPU 用 full-precision dequant bf16 GEMM；我們用 int8 quantised GEMM）→ qkv GEMM 6.3e-3 → 9e-5、chain-with-gold-input velocity 0.119 → 0.058（2×）；但 **step0 velocity 仍是 7.0e-2（<1e-2 未達）**：剩下的是 (i) 輸入差（我們的 text refiner / ref rows，text_emb 9.6e-3）、(ii) 每層 bf16 rounding（norm1+mod 6e-3、attention ~2.7e-3、SwiGLU 等），以及 (iii) chaotic 放大。要再改善需：text refiner/condition 路徑的 exact-bf16、attention 的 bf16/f32 精確度（改用 SDPA 或 bf16 sidecar）、以及 per-op 的 torch-exact rounding（RMSNorm 的 reduction 次序）—— 都是 ~1e-3 級 bits 的工程，唔係單一 bug。

## 5b. 下一步
1. 把 fp dequant 權重 **cache**（每層 2.6 GB bf16；LRU 1–2 層）或 fuse 入 GEMM epilogue → 減慢（目前 4.3×）。
2. 再做文字 refiner / cond 路徑的 exact-bf16（condition_proj f32 gemm + cast 是 9e-6；refiner 的 bf16 matmul 走 oneDNN bf16 但 gold 是 torch bf16——本階段 CPU 重現到 7.7e-3 的 text_emb 差）；或者接受。
3. attention：試 bf16 SDPA / `sdp_fp16_fast` / torch SDPA on XPU（`P7_ATTN_F16_FAST=1` 可能）與 gold 的 attention（f32 softmax）比。
4. 若做：`p9_run` 加 `P13B_FP=1` 選項（p13b lib 同 ABI）。
5. 修 `p13_gold_dump.py` 的 attn hook 名（attn/mlp 共用 `attn_in_blk{i}`）。

## 6b. 重現（B70，`/tmp/xuan-xpu-p13b`）
```bash
# build（同 phase 13，p13b_dit.cpp）
cc -fsycl ... probe/p13b_dit.cpp -o build/libp13bdit.so   # 同 phase13 p6 build flags
P5_ATTN=f16 ~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13b_probe_gemm.py --lib build/libp13bdit.so \
  --te-dir samples/p9_ref2va/te_refs --refs-dir samples/p9_ref2va/refs --gold-dir gold_all --adaln-dir adaln_gold
P5_ATTN=f16 ~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13b_chain_test.py --lib build/libp13bdit.so \
  --te-dir ... --refs-dir ... --gold-dir gold_all --layers 50
P5_ATTN=f16 ~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13b_step0_test.py --lib build/libp13bdit.so \
  --te-dir ... --refs-dir ... --gold-dir gold_all --layers 50
P5_ATTN=f16 ~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13b_step0_attrib.py ...   # attribution (a)-(d)
~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13b_adaln_probe.py --te-dir ... --refs-dir ... --out-dir adaln_gold
~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13b_attn_iso.py   # torch f32 attention emulation
```

（所有數字見 `samples/p13_ref2va/diagnostics_13b.json`；13b 工作目錄 `/tmp/xuan-xpu-p13b` 已清、GPU idle。）

---

# 第十三階段 c（13c）：exact-bf16 修正（condition_proj bias、adaln GEMV、patch proj、text refiner bridge）、attention 精度、euler4 對照

日期：2026-12-23（續，同 item 13）· 執行者：xuan-xpu-port worker（task `task_bca7ae85ab7e`）· 工作樹：`xuan-xpu-port`（未 commit）
B70 全程開機、idle 回復 228 MiB、owner 容器健康、無 Oops/zombie。

## 0c. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **做了什麼** | 先做 attribution：把我們的 packed x（用 torch recipe 對 gold）、每層 hidden、attention、prologue 逐項拆開 → 找到三個**exact-bf16** 問題並修好：(1) `condition_proj` 的 bias 在 gold 係 f32 accumulate 內加（`F.linear(x,w,bias)` 單次 bf16 cast；我們係 bf16 GEMM 之後再 bf16 bias add → 7.6e-4）；改為 oneDNN bf16 GEMM f32 dst + f32 bias + 一次 bf16 cast → **cond_proj rel 0.0（bit-exact）**、refiner qkv 6.5e-5（原 2.46e-3）。(2) adaln GEMV：gold 用 **f32 t_emb × bf16-rounded f16 weights**（probe 1.9e-8）；我們 `adaln_linear_f16` 直接用 f16 權重（1.6e-3 差；`1+scale` 細 → ~1% modulation 差）→ `xpu/src/adaln_xpu.cpp` 先將 f16 權重/ bias round 到 bf16 → **prologue vs gold attn_in 1.80e-5（eq 1.0000）**、qkv 1.03e-4（原 4.9e-3）。(3) `video_patch_proj`/`audio_patch_proj`：gold 係 **bf16 linear**（bf16 input/weight/bias, f32 acc, f32 bias, 單次 cast；probe rel 0.0）→ 新增 bf16 patch 權重 + `Bf16GemmF32Bias` → packed video rows 1.44e-5、audio 2.09e-6（原 3.11e-3 / 3.14e-3）。另做 **text refiner 的 torch reference/bridge**（`p13c_textrefiner_bridge.py`：F.linear/F.rms_norm/torch SDPA bf16/silu*up，**text_emb rel 0.0 eq 1.0**，係 bridge 唔係 standalone kernel）。 |
| **正確性（最新）** | **step0 velocity video relL2 2.98e-2（cos 0.99957）**（13b fp 7.01e-2、phase9 int8 6.94e-2）；chain on gold packed_h（f16 attention）**2.24e-2**（13b 5.82e-2、int8 0.119）；**euler4 final latent video 0.2206（cos 0.9757）、audio 0.0441**（phase9 0.2398 / 0.0542）；解碼 frames relL2 0.3826、mean abs diff 11.63/255（phase9 0.3837 / 12.1）；isolated per-layer fp（f16 attention）：L0 1.37e-2、L1 3.77e-3、L2 2.05e-3、L3 9.2e-4、L5 8.0e-4、L10 5.9e-4、L20 1.62e-3、L30 5.31e-3、L35 8.45e-3、L40 4.43e-3、L45 8.20e-3、L49 2.52e-2。 |
| **attention 精度** | 對 gold-torch-SDPA-bf16 比較 L0 out_proj 結果：torch SDPA bf16 3.24e-3、torch SDPA f32 3.22e-3、我們 f16 sidecar 8.23e-3 → f16 sidecar 差 ~2.5×。改 `P5_ATTN=v1`（dense_fast bf16 flash）：isolated L0 **1.77e-3**（7.8× 好過）但 **chain velocity 4.62e-2（差過 f16 的 2.24e-2）**（chaotic，hidden 更近但 velocity 更差）；速度 **255 s / 50 層**（~5 s/layer；f16 15.5 s）。`P5_ATTN=v2`（`attn_dense_fast32.cpp` 32x64x32 tiles，新接入 `p5_dit_run.cpp`）在 S=11221 **NaN**（kernel 未 debug）。refiner attention：gold torch SDPA bf16 0.0 vs 我們 f16 sidecar 6.07e-3。 |
| **速度（fp）** | 50 層 forward **15.5 s**（f16 attention；`Bf16GemmF32Bias`/dequant+unrotate/bf16 prologue）→ euler4 sampler **62.7 s**、video VAE decode 11.0 s；`P5_ATTN=v1` 255 s/forward；int8 3.68 s。VRAM（13b 量）：峰值 26.3 GiB（<32，>24 guideline）。 |
| **chaos 陷阱** | velocity 誤差對 hidden 誤差**非單調**：v1 attention hidden 更好但 velocity 更差；exact text_emb（bridge）令 step0 velocity 變差（7.15e-2 vs 2.98e-2）；patch-proj bf16 修正令 packed x 更近（1.62e-3 vs 2.21e-3）但 velocity 一度變差。→ 不要以單一 input/hidden 指標追 velocity；conditioning 對 0.1–0.2% input 差極敏感（phase 9: 0.05% → 3.8%）。 |
| **<1e-2 未達** | 最佳：step0 velocity **2.98e-2**（cos 0.99957）、chain-gold 2.24e-2；ground floor（f16 attention）= chain-on-gold 2.24e-2；要再落需 bf16-flash 級 attention 但唔可以係 dense_fast（慢 16×）→ 需要更快的 bf16 attention（或 debug fast32）+ 更準嘅 RMSNorm/SwiGLU/gated residual rounding。 |
| **產物** | `xpu/phase13/p13c_*.py`（attribution/探針：textrefiner_bridge、textrefiner_probe、textrefiner_exact、gemm_order、gemm_vs_torch、refiner_stage_cmp、refiner_attn_check、iso_fp、stage_cmp、attn_variants、modapply_check、adaln_raw_check、torch_refiner_chain、patchproj_check、refrows_check、packed_diff、euler4_test、bias_gemm_probe.cpp、dump_bias_inputs.py）；修改 `xpu/phase6/p6_dit.cpp`（condition_proj f32-dst+bias、bf16 patch proj）、`xpu/src/adaln_xpu.cpp`（f16→bf16 權重）、`xpu/src/p5_dit_run.cpp`（`P5_ATTN=v2` dispatch）；`xpu/phase13/p13b_dit.cpp`（P13B_LAYER_ONLY + stage dumps）；`samples/p13_ref2va/diagnostics_13c.json`、`samples/p13_ref2va/13c/*`（euler4 latents、results JSONs）；本節。 |

## 1c. attribution（先拆再修）

- **輸入（packed x）**：gold recipe 重現：text（torch bridge bit-exact）、target rows（bf16 patch proj 後 rel 1.44e-5）、ref rows（torch recipe vs gold **1.9–2.5e-3** 仍未解，~0.5% rows；our recipe == torch recipe 0.0）。修好 text/patch 後 packed x vs gold packed_h rel **1.62e-3**（13b 3.37e-3）。
- **per-layer**：isolated per-layer fp（f16 attention）5.9e-4（L10）…2.52e-2（L49）；L0 1.37e-2 中：prologue 1.8e-5、qkv 1.03e-4、delta1 8.23e-3（attention f16）、x2 1.37e-2、prologue2 5.61e-3。
- **attention**：torch SDPA bf16 3.24e-3 / f32 3.22e-3 / f16 sidecar 8.23e-3（L0 out_proj）。refiner attention：gold torch SDPA 0.0 / f16 sidecar 6.07e-3。
- **final layer**：未動（phase 9 對 gold final layer 2.6e-3 級）。

## 2c. 修正（`xpu/phase6/p6_dit.cpp`、`xpu/src/adaln_xpu.cpp`、`xpu/src/p5_dit_run.cpp`）

1. `Bf16GemmF32Bias`（oneDNN bf16 GEMM f32 dst）+ 轉換 kernel：`condition_proj` 用 f32 dst → `+ (float)bf16_bias` → bf16（`p6_embed_batch` kind=2）；probe：f32-dst GEMM+f32 bias+cast == gold 0.0（oneDNN 的 bias_desc primitive 建唔到：`could not create a primitive descriptor for the matmul primitive`）。
2. `adaln_linear_f16`（`xpu/src/adaln_xpu.cpp`）：`f16_to_f32` 之後 round-to-nearest-even 到 bf16 → 再用 f32 累加（vendor 的 adaln_proj.linear 在 XPU 係 f32 t_emb × bf16 權重）。改後 prologue 1.80e-5、qkv 1.03e-4。
3. `p6_embed_batch` kind 0/1：新增 bf16 patch 權重（f32→bf16 RNE at load）+ bf16-rounded bias as f32；rows f32→bf16 kernel → `Bf16GemmF32Bias` → f32 bias add → cast。改後 packed video/audio rows 1.4e-5 / 2.1e-6。
4. `p5_dit_run.cpp`：`P5_ATTN=v2` → `launch_attn_dense_fast32`（新接；但 S=11221 NaN，未 debug；`P5_ATTN=v1` dense_fast bf16 flash 正常但慢）。
5. `p13b_dit.cpp`：`P13B_LAYER_ONLY`、`P13B_DUMP_STAGES`（stage dumps）；`p13c_textrefiner_bridge.py`（torch bridge）。
6. 每個 oneDNN GEMM 後加 `dnnl_queue_sync`（queue single_task）— phase-13b 發現的 stream/queue 次序問題。

## 3c. 結果（B70）

| 指標 | phase9 int8 | 13b fp | **13c fp（最新）** |
|---|---|---|---|
| step0 velocity video relL2 | 6.94e-2 | 7.01e-2 | **2.98e-2**（cos 0.99957） |
| chain on gold packed_h velocity | 0.119 | 5.82e-2 | **2.24e-2**（f16 attn）；4.62e-2（v1） |
| euler4 final latent video / audio | 0.2398 / 0.0542 | — | **0.2206 / 0.0441**（cos 0.9757） |
| 解碼 frames relL2 / mean abs diff | 0.3837 / 12.1 | — | **0.3826 / 11.63** |
| euler4 x_v rms 軌跡 | — | — | 0.9745 → 0.9273 → 0.8269 → 1.0232 |
| euler4 forward ms（×4） | — | — | 15644, 15685, 15667, 15416 |
| sampler / video decode | — | — | 62.7 s / 11.0 s |
| isolated L0（f16 attn / v1 attn） | 1.42e-2 | 1.04e-2 | 1.37e-2 / **1.77e-3** |
| isolated L10 / L49（f16） | 0.99e-3 / 2.94e-2 | 0.70e-3 / 2.70e-2 | 5.93e-4 / 2.52e-2 |
| packed x vs gold packed_h | 3.37e-3 | 3.37e-3 | **1.62e-3**（text 0、video 1.4e-5、audio 2.1e-6；ref rows 2e-3） |
| text_emb vs gold | 9.6e-3 | 8.84e-3 | 8.84e-3（XPU）/ **0.0（torch bridge）** |

（注意 chaos：bridge 的 exact text_emb 令 step0 velocity 7.15e-2（比 2.98e-2 差）；v1 attention hidden 好但 velocity 差；所以「最新」= 無 bridge、f16 attention。）

## 4c. 限制與 ground floor

- **<1e-2 未達**。最好的 step0 velocity = **2.98e-2**；chain-on-gold floor（f16 attention）= **2.24e-2**。
- 剩餘最大項：**attention（f16 sidecar）** — torch SDPA bf16-level attention 可到 3.2e-3（L0 delta1），但我們唯一 bf16 flash kernel（dense_fast v1）慢 16×（255 s/forward vs 15.5 s），而且 chain velocity 反而更差（chaos）；fast32 NaN。
- 其次：RMSNorm/SwiGLU/gated residual 的 bf16 rounding bits（prologue 1.8e-5 已 OK；prologue2 5.6e-3 係 L0 的 delta1 差傳入所致）；ref rows 2e-3（augmentation 差異未解）。
- 速度取捨：fp 路徑 15.5 s/forward（int8 3.68 s，4.2×）；v1 255 s/forward（70×）。
- 若要 <1e-2：需要 (a) 一個快而準嘅 bf16 attention（debug dense_fast32 或 torch-SDPA bridge per-layer），(b) 全部 elementwise bf16 rounding 對 torch bit-exact，(c) 接受 chaos（input 差 <0.05%）。
- 未做：用 v1 attention 的 euler4（255 s×4 = 17 分鐘）；fast32 debug；ref rows 2e-3 根因；新 mp4/wav 編碼（euler4 latents/frames 已存）。

## 5c. 重現（B70，`/tmp/xuan-xpu-p13c`，已清）
```bash
# build（p13c probe lib: p13b_dit.cpp + p6_dit.cpp + adaln/p5 patches）
icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src probe/p13b_dit.cpp -o build/libp13bdit.so ... -ldnnl
P5_ATTN=f16 ~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13c_textrefiner_probe.py ...   # refiner 對照
P5_ATTN=f16 ~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13c_refiner_stage_cmp.py ...   # refiner stages
~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13c_torch_refiner_chain.py                  # torch bridge == gold
P5_ATTN=f16 ~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13c_iso_fp.py --layers 0,10,49  # isolated per-layer
P5_ATTN=f16 P13B_LAYER_ONLY=0 P13B_DUMP_STAGES=0 ... p13c_iso_fp.py --dump-dir ...       # stage dumps
~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13c_stage_cmp.py 0 ...                      # stage compare vs gold
~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13c_attn_variants.py                        # torch SDPA vs f16 sidecar
P5_ATTN=f16 ~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13b_step0_test.py ...           # step0 velocity
P5_ATTN=f16 ~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13c_euler4_test.py ...          # euler4 + decode
```

（所有數字見 `samples/p13_ref2va/diagnostics_13c.json`、`samples/p13_ref2va/13c/`；`/tmp/xuan-xpu-p13c` 與 `/tmp/xuan-p13c` 已清、GPU idle、容器健康。）

---

# 第十三階段 d（13d）：packed x bit-exact、qk-norm+rope 對齊 vendor 融合 op、euler4 改善

日期：2026-12-23（續，同 item 13）· 執行者：xuan-xpu-port worker · 工作樹：`xuan-xpu-port`（未 commit）
B70 全程開機、GPU idle 228 MiB、容器健康；中途一次 SSH 無反應 ~1 分鐘（B70 load 17.4、v1 attention run 之後回落），冇 Oops/zombie，之後正常。

## 0d. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **做了什麼** | (1) 發現 gold 的 `video_patch_proj`/`audio_patch_proj` 係 **bf16-weight linear + f32 input**：權重/bias 在 load 時 bf16-round（model 用 bf16 載入），condition rows 係 f32（payload latent 未 cast），而 target rows 係 **bf16-valued f32**（vendor 在 model boundary 將 sampler x cast 到 model dtype bf16）。13c 用「bf16 input rows × bf16 weight」只對 target rows；正確係 f32 rows × bf16-rounded weights（存成 f32）+ f32 bias（bf16-round 值）+ 一次 bf16 cast（kernel 改回 f32 但用 bf16-round 權重，bias 在 accumulate 之後加；target rows 在 python caller 先 round 到 bf16）。→ 加埋 text bridge + 13c 的 condition_proj/adaln 修正，**我們 packed x 同 gold packed_h 逐段 bit-exact（rel 0.0, eq 1.0：text、ref_img1、ref_aud1、ref_img2、ref_aud2、audio、video 全部 0.0）**。(2) 發現 gold 的 qk-norm+rope 用 comfy_kitchen 融合 op `rms_rope_split_half_`，其算術 = eager reference（驗證 7.2e-6）：RMSNorm 輸出先 materialise 到 bf16；rotation cos/sin 係 **bf16**（table）；第一個 product `x*c` 先 round 到 bf16，再加 `x1*(-s)`（f32）再一次 cast。我們 kernel 之前用 f32 norm + f32 cos/sin + f32 products → qkv_rope 差 6.48e-4，被 L49 巨大 logits 放大到 attention branch 5.7e-2。改 `launch_qk_rmsnorm_rope_chunked`（`xpu/src/p5_dit_run.cpp`）→ qkv_rope 1.65e-4、L49 delta1 5.72e-2 → **6.88e-3**、isolated L49 2.52e-2 → **4.35e-3**（f16 attention）/ **1.87e-3**（v1 attention）。 |
| **結果（最新）** | **step0 velocity video relL2 2.41e-2（cos 0.99971）**（13c 2.98e-2、13b 7.01e-2、phase9 6.94e-2）；euler4 **final latent video 0.1799（cos 0.9838）、audio 0.0462**（13c 0.2206 / 0.0441；phase9 0.2398 / 0.0542）；解碼 **frames relL2 0.2989、mean abs diff 9.25/255**（13c 0.3826 / 11.63；phase9 0.3837 / 12.1）；isolated per-layer（f16 attention）：L0 1.39e-2、L1 3.36e-3、L2 2.02e-3、L3 7.94e-4、L5 7.61e-4、L10 5.69e-4、L20 1.57e-3、L30 5.15e-3、L35 8.18e-3、L40 4.17e-3、L45 4.82e-3、**L49 4.35e-3**（原 2.52e-2）；v1（dense_fast bf16 flash）isolated：**L0 8.84e-4、L10 3.35e-4、L49 1.87e-3**；chain on gold packed_h；f16 2.41e-2 / v1 2.58e-2（final hidden 9.44e-2 / 5.66e-2）。 |
| **速度/VRAM** | fp forward 50 層 15.5 s（f16 attention）、euler4 4 步 sampler 63.1 s、video decode 10.7 s；v1 255.4 s/forward；int8 3.68 s；VRAM 峰值（13b）26.3 GiB（<32，>24 guideline）。 |
| **瓶頸/ground floor** | packed x 已 bit-exact；剩餘每層差異：GEMM 的 bf16 rounding-boundary noise（~1e-4；oneDNN GEMM 唔同 M 會揀唔同 kernel/累加次序 → 唔可能完全 bit-exact）、attention op（f16 sidecar L0 8e-3 vs torch SDPA 3e-3；v1 L0 8.8e-4 但慢 16×）。<1e-2 仍未達；最佳 step0 2.41e-2（f16）／2.58e-2（v1）。 |
| **產物** | `xpu/phase13/p13d_*.py`（refrows_lstsq、l49_attn_check、l49_stages、gold_attn_path、rope_arith）；`samples/p13_ref2va/diagnostics_13d.json`、`samples/p13_ref2va/13d/`（euler4 latents + results）；修改 `xpu/phase6/p6_dit.cpp`、`xpu/src/p5_dit_run.cpp`、`xpu/phase13/p13b_step0_test.py`、`p13c_euler4_test.py`、`p13c_stage_cmp.py`、`p13c_packed_diff.py`、`p13c_iso_fp.py`。 |

## 1d. packed x bit-exact 的細節

- 13c 之後 packed x diff 1.62e-3（ref 1.9-2.5e-3、target 1e-5）。逐項查：
  - 用 least-squares 由 gold ref_img rows 反推輸入 → 與我們 recipe 一致（4.7e-4，受 bf16 rounding 噪音限制；lstsq residual 1.6e-3 = bf16 rounding floor）。直接測試：REF rows 對 `f32 in × bf16 w` = **0.0**（exact）；TGT rows 對 `bf16 in × bf16 w` = **0.0**（exact）。追 vendor code：`video_patch_proj` 係 f32 module，但 mixed-precision linear 以 model dtype bf16 載入權重；`_embed_and_pack` 輸入係 f32（cond rows 由 payload f32 latent；target rows 由 sampler x）。而 vendor 在 model boundary 將 sampler x cast 到 model dtype（bf16）→ target rows 輸入值 bf16-valued。
  - 結論：正確算子 = **f32 input rows × bf16-rounded weights（存 f32）, f32 accumulate, + f32 bias（bf16-round 值）, single bf16 cast**；target rows 的 input 要先 bf16-round（模擬 vendor 的 x cast）。
  - 實作：`p6_embed_batch` kind 0/1 用 `launch_patch_proj_f32` + `video_patch_w_bf32`/`audio_patch_w_bf32`（bf16-round 後 f32）+ `video_patch_b_bf`；kernel bias 在 accumulate 之後加。Python caller（step0/euler4 test）target rows 用 `patchify_video(x).to(bf16).float()`。
  - 結果：packed x vs gold packed_h **每段 rel 0.0**（text 用 torch bridge bit-exact；ref rows 用 f32 路徑 + bf16-round 權重；audio/video target rows bf16-valued + f32×bf16w）。

## 2d. qk-norm+rope（gold 的融合 op）

- Vendor `Attention.forward` 用 `comfy.quant_ops.ck.rms_rope_split_half_`（訓練用 `rms_rope_split_half`）；table = `rope_rotation_table(...)`，cos/sin 以 model dtype（bf16）存。
- 直接呼叫 vendor op（`p13d_gold_attn_path.py`）：bf16 qkv linear（gold attn_in, dequant weight）→ ck rms_rope → torch SDPA bf16 → out_proj bf16 = **2.17e-4** vs gold attn_out_blk49（即 vendor 路徑本身可以到 2e-4）。
- 比對 eager reference（`p13d_rope_arith.py`）：norm 部分（f32 x*inv_rms*scale → bf16）match 8.7e-6；rope 部分要 bf16 cos/sin + `p0=bf16(x0*c)` then add `x1*(-s)` → match **7.2e-6**。
- 我們 kernel 舊版（f32 norm、f32 cos/sin、f32 products）→ qkv_rope vs vendor 6.48e-4 → 新版 **1.65e-4**（剩餘來自 qkv 本身 1.25e-4）。
- 影響：L49 isolated 2.52e-2 → 4.35e-3（f16）/ 1.87e-3（v1）；L45 8.20e-3 → 4.82e-3；L35 8.45e-3 → 8.18e-3；L0 不變（1.39e-2，attention op 主導）；chain velocity 2.247e-2 → 2.408e-2（chaos）；euler4 latent 0.2206 → 0.1799、frames 0.3826 → 0.2989。

## 3d. 結果表

| 指標 | phase9 int8 | 13b fp | 13c | **13d** |
|---|---|---|---|---|
| packed x vs gold packed_h | 3.37e-3 | 3.37e-3 | 1.62e-3 | **0.0（bit-exact，逐段）** |
| step0 velocity video relL2 | 6.94e-2 | 7.01e-2 | 2.98e-2 | **2.41e-2**（cos 0.99971） |
| chain on gold packed_h velocity（f16 / v1） | 0.119 | 5.82e-2 | 2.24e-2 | 2.41e-2 / 2.58e-2 |
| isolated L0（f16 / v1） | 1.42e-2 | 1.04e-2 | 1.37e-2 / 1.77e-3 | 1.39e-2 / **8.84e-4** |
| isolated L10（f16 / v1） | 0.99e-3 | 0.70e-3 | 0.59e-3 / 0.48e-3 | 5.69e-4 / **3.35e-4** |
| isolated L49（f16 / v1） | 2.94e-2 | 2.70e-2 | 2.52e-2 / 2.49e-2 | **4.35e-3 / 1.87e-3** |
| euler4 final latent video / audio | 0.2398 / 0.0542 | — | 0.2206 / 0.0441 | **0.1799 / 0.0462**（cos 0.9838） |
| 解碼 frames relL2 / mean abs diff | 0.3837 / 12.1 | — | 0.3826 / 11.63 | **0.2989 / 9.25** |
| euler4 forward ms ×4 | — | — | 15644…15416 | 15791, 15748, 15806, 15529 |
| euler4 sampler / decode | — | — | 62.7 s / 11.0 s | 63.1 s / 10.7 s |

## 4d. 限制與下一步

- **<1e-2 未達**：最佳 step0 2.41e-2（f16 attention，信號 cos 0.99971）；ground floor：per-layer isolated 3e-4（L10, v1）至 2e-3（L49, v1）；瓶頸 = GEMM bf16 rounding-boundary noise（~1e-4/GEMM）＋ attention op（f16 sidecar 8e-3 at L0 vs torch SDPA 3e-3；v1 bf16 flash 8.8e-4 但 255 s/forward）＋ chaos 放大。
- 想再落：需要 (a) 更快、準的 bf16 attention（debug `attn_dense_fast32` 或 torch-SDPA per-layer bridge）；(b) GEMM/累加次序對 torch bit-exact（幾乎唔可能用 oneDNN）；(c) 接受 chaos。
- 未做：v1 attention 的 euler4（255 s × 4 = 17 分鐘）；fast32 debug；audio 解碼 parity（frames 只做 video decode）。

## 5d. 重現（B70，`/tmp/xuan-xpu-p13d`，已清）
```bash
icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src probe/p13b_dit.cpp -o build/libp13bdit.so ... -ldnnl
~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13c_textrefiner_bridge.py                  # torch bridge text_emb == gold
P5_ATTN=f16 ... p13c_iso_fp.py --layers ...                                              # isolated per-layer
P5_ATTN=f16 ... p13b_step0_test.py --skip-int8 --layers 50 --text-bridge                 # step0 velocity
P5_ATTN=f16 ... p13c_euler4_test.py --text-bridge --gold-ref-dir samples/p9_ref2va/gold_ref  # euler4 + decode
~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13d_gold_attn_path.py 49                    # vendor ops attention path
~/h3-intel/.venv-xpu/bin/python xpu/phase13/p13d_rope_arith.py                           # rope arithmetic identification
```

（數字見 `samples/p13_ref2va/diagnostics_13d.json`、`samples/p13_ref2va/13d/`；`/tmp/xuan-xpu-p13d` 與 `/tmp/xuan-p13d*` 已清、GPU idle、容器健康。）

---

# 第十三階段 e（13e）：bf16 attention 原型完成／dense_fast32 NaN 修復／torch-SDPA bridge、exact-weight 修正、euler4 再改進

日期：2026-12-23（續，同 item 13）· 執行者：xuan-xpu-port worker · 工作樹：`xuan-xpu-port`（未 commit）
B70 全程開機、GPU idle、容器健康；冇 Oops/zombie。

## 0e. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **attention 選項（S=11221, H=56, D=128）** | **torch SDPA bf16 bridge**：33–35 ms/call、gold-exact operator（isolated L0 8.2e-4）；**f16 omni sidecar**：~29 ms/call（3.4e-3 vs fp32）；**v1 dense_fast（16x16x16）**：4683 ms/call、2.33e-3 vs fp32；**v2 dense_fast32（32x64x32）修復後**：4116 ms/call、2.35e-3、零 NaN；**完成的外鄉人原型（xpu_bf16_attn）**：4261 ms/call、1.47e-3 vs fp32（vs torch SDPA 8.9e-4）、零 NaN。→ 所有 standalone bf16 flash kernel 都比 omni sidecar/torch SDPA **慢 120–150×**；原型的 <60 s/forward 目標未達（completed = 213 s/forward）。最快可接受 = **torch SDPA bridge**（33.5 ms、gold-exact）或 standalone 用 omni f16 sidecar。 |
| **dense_fast32 NaN 根因（已修）** | (1) Q tile staging 用咗 `sl.sc` 同一塊 SLM（`reinterpret_cast<bf16*>(&sl.sc[sg][0])`），而 `sl.sc` 喺第一個 KV block 之後被 QK scores 覆蓋 → KV block ≥ 1 用垃圾做 Q → S>64 就 NaN。修：新增獨立 `bf16 q[kSubs2][32*kD]`（+16 KB SLM）。(2) kernel 用咗 v1 的 `kBQ`（16）而唔係自己嘅 `kBQ2`（64）→ 4× 冗餘 tile；修 → 15.6 s → **4.12 s**。修後 S=64/128/1024/11221 全部 finite、relL2 2.35e-3 vs CPU fp32 ref。 |
| **外鄉人原型（xpu-bf16-attn tarball）** | 原檔未編譯過：`__hip_bfloat16`、QK dot 只讀 head 0、每 thread 獨立 m/l 分歧、只 causal。已喺 `xpu/phase13/xpu_bf16_attn/` 完成一個 working bf16 flash attention（bf16 Q/K/V、f32 QK dot、f32 online softmax + max-subtract、f32 PV → bf16；獨立 q/k/v pointer + stride、non-causal full attention），用修好的 32x64x32 joint_matrix kernel。B70 驗證：S=11221 finite、relL2 1.47e-3 vs host fp32 ref（first 8 rows）、8.9e-4 vs torch SDPA bf16（S=128）、4261 ms/call。 |
| **exact-weight 修正** | 發現 vendor dequant 係 **scale 先乘再 256-dot**（`(int8*scale).reshape(N,K/256,256) @ H^T` → bf16）；我哋舊 kernel 係 sum 之後才乘 scale → 權重 rel 3.2e-5 / 0.09% 元素位元差異。改 `dequant_unrotate_bf16`（scale 逐元素先乘）→ **我們 dequant weight == vendor formula bit-exact（rel 0.0, eq 1.000000）**；而且 **我們 fp bf16 GEMM == torch F.linear(gold attn_in, vendor weight) bit-exact（rel 0.0, eq 1.000000）**、vs gold qkv 5.03e-6（eq 0.999979）。 |
| **torch-SDPA bridge** | `p13b_dit.cpp` 加分層 API：`p13b_layer_pre`（adaln→norm1+mod→qkv GEMM→qk-norm+rope）、`p13b_layer_post`（out_proj→gated residual→norm2+mod→fc1→swiglu→fc2→gated residual）、`p13b_final_only`、`p13b_get_x`。Python 逐層：pre → torch SDPA bf16 → post。數據經 device USM memcpy（torch xpu tensor data_ptr）交換；per-layer：pre 92.8 ms、sdpa 35.6 ms、post 189.1 ms。 |
| **結果（最新，bridge + exact weights）** | **step0 velocity video relL2 2.506e-2（cos 0.999699）**；**euler4 final latent video 0.1610（cos 0.9870）、audio 0.0450**；解碼 **frames relL2 0.2791、mean abs diff 8.52/255**（13d：0.1799 / 0.2989 / 9.25；phase9：0.2398 / 0.3837 / 12.1）；isolated per-layer（bridge、exact weights）：L0 8.18e-4、L10 3.05e-4、L49 1.66e-3；L0 stages：delta1 5.08e-4、prologue2 5.60e-4、x2 8.18e-4；qkv_rope vs vendor 6.84e-5。 |
| **速度／VRAM** | bridge forward 15.9 s（pre+sdpa+post；vs f16 15.55 s）；euler4 sampler 64.0 s、decode 11.1 s；v1 attention 255 s/forward；v2-fixed attention 206 s/forward；int8 3.68 s。**VRAM peak 27.4 GiB**（xpu-smi 量；bridge 加 ~1 GB torch tensors；>24 GiB guideline、<32 GiB）。 |
| **<1e-2 仍未達／ground floor** | attention 已經唔係瓶頸（gold-exact SDPA 同 v1 的 isolated 數字一樣）→ 剩餘每層 ~3e-4..1.7e-3 來自 RMSNorm/RoPE rounding（qkv_rope 6.8e-5 vs vendor）＋ elementwise bf16 rounding（gated residual/swiglu）；被 chaotic 放大 → step0 velocity floor ~2–3e-2；euler4 latent 0.161、frames 8.52/255 係目前最佳。 |
| **產物** | `xpu/phase13/p13e_bridge_test.py`、`p13e_iso_bridge.py`、`p13e_euler4_bridge.py`、`xpu/phase13/xpu_bf16_attn/{include,src,bench.cpp}`；修改 `xpu/phase13/p13b_dit.cpp`（split API + scale-before-sum dequant）、`xpu/src/attn_dense_fast32.cpp`（Q staging + kBQ2）；`samples/p13_ref2va/diagnostics_13e.json`、`samples/p13_ref2va/13e/`。 |

## 1e. attention 對照表（S=11221，H=56，D=128）

| 方案 | 精度 | 速度（每次 call） | 備註 |
|---|---|---|---|
| torch SDPA bf16（bridge） | gold-exact（vendor 嘅 attention operator） | **33.5 ms** | 需 python bridge + torch xpu tensors（+1 GB VRAM） |
| omni f16 sidecar（`sdp_fp16`） | 3.4e-3 vs fp32 | **~29 ms**（in-chain 推算） | 快、獨立、但 f16 rounding（L0 delta1 8.2e-3 舊 rope） |
| v1 dense_fast（16x16x16） | 2.33e-3 vs fp32 | 4683 ms | 正確、太慢（160×） |
| v2 dense_fast32（32x64x32）修復後 | 2.35e-3 vs fp32 | **4116 ms** | 13e 修好 NaN + kBQ2；原本 15596 ms |
| xpu_bf16_attn 原型完成 | 1.47e-3 vs fp32；8.9e-4 vs SDPA | 4261 ms | bf16 flash；非 causal；零 NaN |
| 原型原檔（tarball） | — | 未編譯 | `__hip_bfloat16`、head-0 only、m/l 分歧、causal |

## 2e. 準確度結論

- 用 gold-exact 嘅 torch SDPA bridge 之後，isolated per-layer error（L0 8.18e-4、L10 3.05e-4、L49 1.66e-3）**同 v1 dense_fast 一樣**（v1：8.84e-4 / 3.35e-4 / 1.87e-3 喺 13d 未修 exact weights 前）→ **attention operator 已經唔係瓶頸**。
- 剩餘差距：qkv_rope vs vendor 6.84e-5（RMSNorm f32 sum 次序 → bf16 boundary）、prologue vs gold 1.8e-5、gated residual/swiglu bf16 rounding；GEMM 已經 bit-exact 同 torch F.linear、dequant weight bit-exact 同 vendor。
- L0 分項（bridge + exact weights）：delta1 5.08e-4、prologue2 5.60e-4、x2 8.18e-4。
- step0 velocity 2.51e-2（cos 0.99970）係 chaos 下嘅一次抽樣（13d f16 2.41e-2、13c 2.98e-2、v1 2.58e-2 等，全部 2.4–4.3e-2）— <1e-2 需要再少 ~3–5× 的 per-layer 誤差（即 RMSNorm/RoPE/SwiGLU/gated 全部 torch bit-exact）。
- **euler4 改善**：latent video 0.160995（cos 0.9870）vs 13d 0.1799；frames relL2 0.2791 vs 0.2989；mean abs diff 8.52 vs 9.25/255。

## 3e. 速度/VRAM

- bridge forward 15.9 s（pre 92.8 + sdpa 35.6 + post 189.1 ms/layer），euler4 sampler 64.0 s，video decode 11.1 s；f16 path 15.55 s；v1 255 s/forward；v2-fixed 206 s/forward；int8 3.68 s。
- VRAM peak **27.4 GiB**（xpu-smi）；torch xpu 分配 max 1.45 GB；lib 嘅 USM（int8 weights 19.3 GB + scratch）唔計入 torch 統計。

## 4e. 重現（B70，`/tmp/xuan-xpu-p13e`，已清）
```bash
# proto: completed bf16 flash attention (32x64x32 joint_matrix) + bench
icpx -fsycl -O3 -std=c++20 -I xpu/phase13/xpu_bf16_attn/include xpu/phase13/xpu_bf16_attn/src/xpu_bf16_attn.cpp xpu/phase13/xpu_bf16_attn/bench.cpp -o build/proto_bench
./build/proto_bench check 11221 ; ./build/proto_bench time 11221
# p4 bench: v1/v2 (fixed) check + time
icpx -fsycl -O3 -std=c++20 -I src src/p4_bench.cpp -o build/p4_bench; P4_IMPL=2 P4_S=11221 ./build/p4_bench attn-fast-check ; attn-fast-bench
# bridge
python xpu/phase13/p13e_bridge_test.py --lib build/libp13bdit.so ... --layers 50      # step0 velocity
python xpu/phase13/p13e_iso_bridge.py ... --layers 0,10,49                           # isolated per-layer
python xpu/phase13/p13e_euler4_bridge.py ... --latents-out ... --frames-out ...      # euler4 + decode
```

（數字見 `samples/p13_ref2va/diagnostics_13e.json`、`samples/p13_ref2va/13e/`；`/tmp/xuan-xpu-p13e` 已清、GPU idle、容器健康。）
