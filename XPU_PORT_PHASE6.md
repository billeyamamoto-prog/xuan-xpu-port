# XPU 第六階段：補齊 DiT conditioning/sampler、組裝最短影片 pipeline（第一片 xuan-XPU pipeline 輸出）

日期：2026-12-21 · 執行者：xuan-xpu-port worker（worker `task_cd3fb2dd980d`）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_POC.md`…`XPU_PORT_PHASE5.md`、`docs/PORTING_XPU.md`。
所有數字皆同一天、同一張 B70（Arc Pro B70 32GB）實測；owner venv / ComfyUI / 系統套件皆**唯讀**，未修改。

---

## 0. 摘要（TL;DR）

| 項目 | 狀態 | 驗證結果（B70 實測） |
|---|---|---|
| **DiT 條件路徑**（`video_patch_proj`/`audio_patch_proj` fp32、`condition_proj` bf16、`token_refiner` 2×BF16 block、final `adaln_proj`） | **已實作**（`xpu/phase6/p6_dit.cpp`，ctypes library） | patch proj vs torch **1.66e-3 / 1.72e-3**；condition_proj+token_refiner vs fp32 ref **5.8e-3**、vs ComfyUI gold **5.9e-3**（gold vs fp32 5.7e-3）；standalone final layer on gold hidden **2.1e-3** |
| **PackedLayout / position grid / token tags / mod rows / cos-sin** | **已實作**（`xpu/phase6/p6_layout.py`，原創） | 與 ComfyUI `PackedLayout` **position_ids 最大差 0.0**、segments / img_pos / audio_pos 全等 ✅ |
| **sampler / scheduler**（shift_v=12 / shift_a=3、`simple` sigma grid、euler / res_multistep、audio_scale=4 carry） | **已實作**（Python orchestrator，呼叫 C++ velocity） | 與 ComfyUI 語意相同（同一 sigma grid `[1.0, 0.98824, …, 0.63158, 0.0]`）；audio 軌跡幾乎完全一致（final audio latent 之差 **relL2 1.28e-2**） |
| **TE（Qwen3-VL 32B int8, ComfyUI/owner venv）** | **已接**（`p6_te.py`，read-only） | load 24.5 s（冷）/ 3.3 s（熱）；30-token prompt encode **2.45 s** → cond [1,30,5120] bf16 + text_tags [30]（全 1） |
| **VAE decode（video int8 ConvROT / audio fp32, ComfyUI/owner venv）** | **已接** | video 39f 512×768 decode **7.7 s**；audio **1.6 s** → wav 32 kHz stereo |
| **mp4 / wav**（PyAV） | **已接** | `samples/p6_res8/xuan_xpu_p6.mp4` (1.76 MB, 39f, 24 fps) + `xuan_xpu_p6.wav` |
| **端到端（TE→layout→DiT→sampler→VAE→mp4）** | **可以跑完**：39f 512×768, 4 steps euler **27.8 s**；8 steps res_multistep **32.5 s**（不含 TE 27 s；DIT load 9–14 s 可重用） | ⚠ **影像品質仍是噪聲**（見 §6）：audio 接近 ComfyUI gold（relL2 1.3e-2），**video velocity 與 gold 差 relL2 0.79–0.85**，解碼出來像噪聲（frame 相鄰差 0.037 vs gold 0.007；inter-frame 差 35 vs gold 2.6）|
| **重要發現（Phase 3–5 的 ConvRot 權重基底 bug）** | **已修**（`xpu/src/p5_dit_run.cpp` load 路徑，見 §5） | 舊 phase-3..5 在 load 時再 rotate 權重（`W_stored@H`），等於把 activation 的 H 消掉 → 不是 ComfyUI 的 operator（`(xH)W_stored^T`）。修正（用 stored int8 權重原樣）後：layer 0 isolated parity 由 **relL2 1.10 → 5.2e-3（v1 attn）/ 5.1e-2（omni attn）**；全 50 層 isolated 0.9e-3–1.5e-2（v1）|
| **逐層 parity vs ComfyUI gold（int8）** | 已量（isolated，見 §4.4） | v1 attn: **0.9e-3 – 1.5e-2**；omni attn: 1.2e-3 – 2.1e-2（layer 0 例外 5.1e-2）|
| **50 層 chain vs gold** | 已量 | hidden state relL2：omni 8.7e-2、v1 5.0e-2；→ video velocity relL2 **0.79–0.85**（gold 的 8-step 採樣輸出是平滑影片，我們的不是）|

**一句話**：條件路徑、PackedLayout、sampler、TE/VAE/mp4 全部接好，能找到並修好 phase-3..5 遺留的 ConvRot 權重基底語意 bug（並確認 isolated 逐層 parity 全在 1e-2 級），
也能在 B70 上跑完整條 xuan-XPU pipeline 產出 `samples/p6_res8/xuan_xpu_p6.mp4`（39f 512×768，8 steps，含音訊）；
**但影像品質目前仍是噪聲**：50 層累積的數值差異（隱藏狀態在 t≈0 時 rms 2→7694、outlier dims absmax 2.8e6）令 video velocity 與 ComfyUI gold 相差 ~0.8 relL2，
而 gold 同一 pipeline（同 prompt/seed/steps）是平滑影片。下一步要縮小 per-layer 數值差（見 §8）。

---

## 1. 環境與驗證

| 項目 | 值 |
|---|---|
| GPU | Intel Arc Pro B70 32GB — 全程開機，**無 engine reset**；owner 容器（open-webui、artex、juice-shop）未停/重啟；`sudo -n docker ps` 正常、`xpu-smi stats -d 0` 開機後 GPU 0 % / 568 MiB |
| oneAPI / dnnl | DPC++ 2026.2.1、dnnl 2026.1.1（`libdnnl.so.3`；`dnnl::engine{kind::gpu,0}` = SYCL Level-Zero engine） |
| 對照環境 | `/home/imbelliz/h3-intel/.venv-xpu/bin/python`（torch 2.15.0+xpu，comfy_kitchen 0.2.40 + comfy_kitchen_xpu_runtime 0.2.41，comfy 0.30.2 vendor）— **唯讀，未修改** |
| 模型 | `.../diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors`（20.97 GB）、TE `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors`（27.14 GB）、video VAE `vae/minimax_h3_video_vae_int8_convrot.safetensors`（2.81 GB）、audio VAE `vae/minimax_h3_audio_vae_fp32.safetensors`（0.605 GB） |
| B70 工作目錄 | `/tmp/xuan-xpu-p6/`：`src/`（phase-5 src + `p6_dit.cpp`）、`build/libp6dit.so`、`p6_run.py`、`p6_te.py`、`p6_layout.py`、`te_39f_30tok/`（TE 輸出）、`dumpall/`（gold 每層隱藏狀態）、`gold_pipeline/`、`out_fixed_res8/`、`out_fixed_euler4b/`、`out_res8_v1/` |
| 建置 | `source /opt/intel/oneapi/setvars.sh; cd /tmp/xuan-xpu-p6 && icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p6_dit.cpp -o build/libp6dit.so -I /opt/intel/oneapi/dnnl/2026.1/include -L /opt/intel/oneapi/dnnl/2026.1/lib -ldnnl -Wl,-rpath,/opt/intel/oneapi/dnnl/2026.1/lib -ldl`（~2 min） |
| 大小 | 39f 512×768：`latent_t=12`、`lat_h=48`、`lat_w=32`、`audio_t=65` → video rows 4608（=12·24·16）、audio rows 130、text 30 → **S=4768 = 298·16**（S%16==0 → omni attention 可用） |

### 重現指令（B70）

```bash
# 0) 準備 /tmp/xuan-xpu-p6：src= xpu/src + xpu/phase6/p6_dit.cpp；p6_run.py/p6_layout.py/p6_te.py
#    （xpu/phase6/ 全部檔案 scp 到工作目錄）
# 1) TE：Qwen3-VL 32B int8（owner venv 唯讀；平鋪 checkpoint key 要加前綴 qwen3vl_32b.transformer.）
~/h3-intel/.venv-xpu/bin/python p6_te.py --out /tmp/xuan-xpu-p6/te_39f_30tok \
  --prompt "A quiet cinematic landscape at sunrise with subtle natural motion, gentle camera drift, and matching ambient sound, soft golden light on the water and distant hills."
#    → TE 24.5 s（冷）+ encode 2.45 s → cond.bf16 [30,5120]、text_tags.i32 [30]
# 2) 建置 libp6dit.so（見上）
# 3) 整條 pipeline（TE 輸出 → PackedLayout → 50 層 DiT×steps → VAE → mp4）
~/h3-intel/.venv-xpu/bin/python p6_run.py --te-dir /tmp/xuan-xpu-p6/te_39f_30tok \
  --out-dir /tmp/xuan-xpu-p6/out_fixed_res8 --frames 39 --width 512 --height 768 \
  --steps 8 --sampler res_multistep --seed 1
#    → 32.5 s（DiT load 9 s、8× forward 1.2 s、final ×8 10 ms、video VAE 7.7 s、audio VAE 1.6 s）
# 選項：--sampler euler --steps 4（27.8 s）；P5_ATTN=v1 用 phase-4 joint_matrix kernel（正確但 ~45 s/forward）；
#       --skip-vae（只跑 DiT 部分）；P6_WEIGHT_ROTATE=1 還原 phase-3..5 舊的權重再旋轉行為
# 4) 逐層 parity / gold 對照（見 §4）：p6_isolated_all.py、p6_ref_block_any.py、p6_dbg_stages.py、p6_gold_pipeline.py 等
```

---

## 2. 本階段實作

### 2.1 新增檔案（原創，Apache-2.0）

| 檔案 | 說明 |
|---|---|
| `xpu/phase6/p6_dit.cpp` | **xp6 DiT library**（`extern "C"`）：`#include "p5_dit_run.cpp"`（重用 phase-5 的 50 層 `run_block`、`run_final_layer`、AdaLN、attention dispatch、weight loader）＋ 新增：`p6_open/p6_close/p6_reset/p6_upload/p6_embed_batch/p6_text_rope/p6_forward`；BF16 GEMM 走 oneDNN（`dnnl::matmul` bf16×bf16→bf16，weight desc 用 `format_tag::ba` + dims {K,N} = 對 `[N,K]` row-major 權重）；patch proj 用 fp32 SYCL kernel；`token_refiner` 2 個 block：RMSNorm → qkv GEMM → QK RMSNorm（identity cos/sin，**refiner attention 無 rope**，見 §4.2）→ dense attention（omni/v1 dispatch）→ out_proj GEMM → residual → RMNorm → fc1 → SwiGLU → fc2 → residual → final_norm。另有 debug：`p6_stage_qkv`/`p6_stage_block`（逐 stage dump）、`P6_DUMP_DIR`/`P6_DUMP_LAYERS`、`P6_LAYER_ONLY=L`（isolated 單層） |
| `xpu/phase6/p6_layout.py` | **PackedLayout**（原創）：segments `[text｜cond｜refs｜audio｜video]`、3 軸 (t,h,w) 位置網格（`_frame_grid` 的面積正規化 h/w 軸、video t 的 exclusive cumsum（FRAME_PER_TOKEN=(1,4,4,4,4) × FRAME_RESCALE 5/3）、audio 的 channel-major stereo grid）、keyframe/ref blocks（fl2va/ref2va：image/audio/video/video_audio loader 規則）、`time_shift_sigma`/`time_snr_shift`、`temporal_shape`/`video_latent_t`/`align_frame_count`、`build_t_rows`（unique t → mod_row = t_row·3+tag；text token tags 分成 run；final rows）、`rope_cos_sin`（[S,3]·inv_freq → [S,48] cos/sin）|
| `xpu/phase6/p6_te.py` | TE stage：owner venv（唯讀）開 ComfyUI `MiniMaxH3Tokenizer` + `comfy.sd.CLIP(type minimax)`，在 xpu 上跑 Qwen3-VL 32B int8（50 層），輸出 `cond.bf16` [L,5120]、`text_tags.i32` [L]（全 1）、`cond_meta.json`。關鍵：checkpoint key 是平的（`model.layers…`），`CLIP` 期望 `qwen3vl_32b.transformer.` 前綴 → 直接給前綴（ComfyUI `load_text_encoder_state_dicts` 內部就是這樣做的）；dtype bf16；`miniMax` tokenizer 不加 chat template |
| `xpu/phase6/p6_run.py` | orchestrator：載 TE 輸出 → PackedLayout → `libp6dit.so`（ctypes）→ sampler loop（Python；ComfyUI ModelSamplingAV 語意）→ ComfyUI `comfy.sd.VAE`（video int8、audio fp32）decode → PyAV mp4/wav → preview PNG / timings.json。sampler：`simple_scheduler_sigmas`（time_snr_shift(12, (i+1)/1000)，simple pick）、`euler`、`res_multistep`（與 ComfyUI k_diffusion 同一公式：t_fn=-lnσ、phi1/phi2、sigma_fn=exp(-h)、**最後一步 σ_next==0 走 Euler**）、audio carry（`carry=σ_a/σ_v`；model_output audio = (1−scale)(x_a·carry) + (1+(scale−1)σ_a)·raw_a；採樣後 /audio_scale）、audio_scale=12/3=4 |
| `xpu/phase6/p6_build.py` | 準備 `/tmp/xuan-xpu-p6/src`（複製 phase-5 src + p6_dit.cpp） |

### 2.2 修改（bug 修正）

| 檔案 | 修改 |
|---|---|
| `xpu/src/p5_dit_run.cpp` | (a) `load_rot_weight()`：新增 `P6_WEIGHT_ROTATE` env 開關（預設 0 = **stored-basis**：權重原樣使用、weight_scale 用 checkpoint 的 `weight_scale`；`P6_WEIGHT_ROTATE=1` 還原 phase-3..5 的 load-time rotate 行為）。原因見 §5。(b) `launch_final_modulate()`：`final_mod_row[r] < 0`（text rows）之前會讀 `raw_adaln[-1·2H]`（OOB，UB）→ 改為寫 0 並 return（phase-5 的 forward 在 text rows 有這個 UB；不影響 video/audio rows 的值，但修掉） |

### 2.3 沒有改的

- owner venv / ComfyUI vendor / 模型檔 / 系統套件：**只讀**。無 pip install。
- 沒有 git commit。working tree 保留。

---

## 3. 正確性（B70 實測）

### 3.1 條件路徑 parity（vs torch / ComfyUI gold）

| 測試 | 結果 |
|---|---|
| `video_patch_proj` / `audio_patch_proj`（fp32 SYCL kernel，real cond rows） | relL2 **1.66e-3 / 1.72e-3** vs torch fp32（bf16 輸出舍入） |
| `condition_proj` + `token_refiner`(2×) vs fp32 torch ref（real cond，30 rows） | lib **5.83e-3**；ComfyUI gold（`preprocess_text_embeds`, xpu bf16）**5.70e-3**；lib vs gold **5.86e-3** |
| refiner rope | 第一次對照發現差異（relL2 0.37→1.39）：ComfyUI `Attention.forward(rope_freqs=None)` → **refiner attention 沒有 RoPE**。修：p6_dit 對 refiner 用 identity cos/sin（=1/0）→ 5.8e-3 |
| oneDNN bf16 GEMM weight desc | `dims {N,K} format_tag::ab`／`{K,N}` strides `{N,1}` 都建不出/算錯；**`dims {K,N}` + `format_tag::ba`** 才等於「a @ w^T（w 是 [N,K] row-major）」；用已知矩陣實測驗證（out 逐元素正確） |
| `p6_stage_qkv`（block0: adaln mod6 → RMSNorm+mod+ConvRot prologue → qkv GEMM）vs gold | **qkv relL2 6.1e-3**（rms 3.9215 vs 3.9213）；我們的量化 h（qi8·qscale）vs gold-h-rotated **1.25e-2**；mod6 rms [0.182, 0.7, 0.13, 0.069, 0.764, 0.193] |
| block0 stage dump vs gold（omni）：postrope qkv vs fp32 ref 5.2e-3；attn out；delta1；x1；fc1；delta2；x2 | attn out **3.72e-2**（gold attn vs fp32 6.5e-3；SDPA on xp qkv vs ref 4.7e-3）；delta1 3.0e-2；x1 2.46e-2；fc1 2.65e-2；delta2 5.2e-2；x2 5.07e-2 |
| standalone final layer（feed gold 的最終 hidden state `g_in_50`；`P6_LAYER_ONLY=999`）| video rows **relL2 2.12e-3**（cos 0.99998）→ final layer 本身正確 |
| sampler 語意 | 與 ComfyUI 相同 sigma grid；audio 軌跡（x_a rms：4.054→4.210→4.591→7.892 vs gold 4.056→4.213→4.597→7.871）幾乎一致；**audio latent vs gold relL2 1.28e-2** |
| PackedLayout | vs ComfyUI `PackedLayout(30,12,48,32,65)`：**position_ids max abs diff 0.0**、segments = `[(0,30,'text'),(30,160,'audio'),(160,4768,'video')]`、img_pos/img_update/audio_pos/audio_update 全等 |
| TE | `p6_te.py`（owner venv）→ cond [1,30,5120] fp32/bf16；我們 lib 的 text_emb（condition_proj+refiner on TE cond）vs gold `preprocess_text_embeds` 5.86e-3（同上）|

### 3.2 重要：ConvRot 權重基底 bug（Phase 3–5 遺留）

- **發現**：用 ComfyUI 官方 `MiniMaxH3Model.apply_model` 在同一真實資料（step0：noise、sigma=1.0、real cond、real layout）跑 gold，gold 的 block-0 attention 輸入 `attn_in`（modulated RMSNorm）與我們一致（relL2 0.76 %），**但 gold 的 qkv 與我們差 relL2 2.31**（cos 0.16）。直接呼叫 `comfy_kitchen.int8_linear(x, w_int8, w_scale, convrot=True)` 也重現 gold 的 qkv（vs gold 4.5e-3），而 fp32 dequant `x @ W^T` 等於我們的 qkv。
- **原因**：這顆 checkpoint 的 int8 權重**已經在 ConvRot（regular Hadamard，G=256）旋轉基底**（ComfyUI/comfy_kitchen、xuan 的 `load_tiled_i8_linear` 都是原樣使用 stored int8 權重、只對 activation 做 online 旋轉：`y = (x H) W_storedᵀ`）。Phase 3–5 在 load 時又用 FWHT 對 stored 權重再做一次旋轉（`W_stored·H`，因為 H²=I 就回「unrotated」），於是 activation 的 `H` 被消掉：`y = x W_storedᵀ` —— 不同的 linear operator。Phase 3–5 的「fp32 參考」（`x @ (w·s)^T`）也是同一個假設 → 所以當時的 parity 自洽（3.4e-2…）但與真模型不一致。
- **修正**：stored-basis 模式（預設）：不改權重、用 checkpoint 的 per-row `weight_scale`；activation 照舊做 ConvRot（prologue 已是 `x·H`）。`P6_WEIGHT_ROTATE=1` 保留舊行為以重現 phase-3..5 數字（認為 phase-3..5 的 kernel 正確性依然是對的：prologue 旋轉、int8 GEMM、scale 都對；錯的是「weight 要不要先旋轉」的語意）。
- **修正後 gold 對照**（step0, sigma=1.0，S=4768；ComfyUI gold = `apply_model`）：
  - 全 50 層 chain hidden state vs gold：**relL2 0.0519 / 0.0211 / 0.0293**（layer 0 / 1 / 19）、0.176（layer 47）；最終 hidden（g_in_50）**0.0869**（omni attn）；v1 attn 0.0499
  - 舊（rotate 模式）是 relL2 1.10（layer 0）→ 修正後降到 5e-2（omni）/ 5.3e-3（v1）
  - **isolated**（把 gold 的 block-L 輸入餵給我們 block L，比 gold 的 block-L 輸出；全 50 層 `dumpall/g_in_*.bf16`）：omni: layer0 **5.07e-2**、1: 8.24e-3、2: 9.40e-3、5: 2.26e-3、10: 1.18e-3、19: 4.13e-3、25: 5.08e-3、30: 1.59e-2、35: 2.06e-2、40: 8.37e-3、45: 1.51e-2、49: 2.09e-2；v1: **5.27e-3**、6.27e-3、2.45e-3、1.43e-3、8.93e-4、2.24e-3、3.25e-3、8.25e-3、1.05e-2、5.69e-3、9.81e-3、1.53e-2 → **逐層都與 ComfyUI int8 gold 在 1e-3–1e-2 級**（v1），與 phase-5 合成資料 isolated 數字同級。
  - 註：`P5_ATTN=omni` 的 omni sidecar 在 S=4768 對 fp32 的誤差是 3.7e-2（S 越大越差：phase-4b random S=1024 9.9e-3、S=4096 1.9e-2）；v1 joint_matrix kernel 把 layer 0 拉到 5.3e-3（正確但 45 s/forward，慢 ~35×）。
  - gold 自己的 int8 誤差量級：fp32 torch ref vs gold block0 3.8e-3（所以 gold 的 int8 幾乎等於 fp32）；我們 v1 的 block0 vs gold 5.3e-3。

### 3.3 「chain 誤差放大」的事實

- 50 層的 hidden state 在 sigma≈1.0（t=0）**rms 2.26 → 47.7（layer0）→ 404（l19）→ 7694（final）**；**outlier：absmax 2.8e6（dim 3474）、top-10 dims 佔 28% 能量、row 24 rms 3.8e4、row 0 3.3e4**（text rows）。這不是 bug（gold 一樣），但令 tiny 相對誤差被放大。
- 敏感性實驗（把 gold 的最終 hidden state 加 random noise，跑我們的 final layer）：ε=1% → velocity relL2 **2.6%**；ε=5% → 13%；ε=8.7% → 22%。**但**我們 chain 的隱藏狀態雖然 relL2 只 0.05–0.087，velocity 誤差卻是 **0.79–0.85**（大 4–6 倍於隨機擾動）→ 誤差集中：**top 100 rows 佔 72% 誤差能量**（text row 16 per-row rel err 2.25、row 24 0.39）；這些 outlier rows 被 final head 的 modulation 放大。
- 結果：video velocity 差 0.8（cos 0.70）→ audio velocity 只差 0.013（cos 0.9999）→ audio 軌跡/波形接近 gold，video 軌跡（x_v rms：我們 1.004→1.012→1.055→1.941 vs gold 0.976→0.932→0.842→1.163）偏離 → 解出來是噪聲。
- gold 同一 pipeline（同 prompt/cond/seed/sigmas/steps，用 ComfyUI 官方 model（`apply_model`）+ 我照抄的 sampler loop + 同一 VAE）：
  - 4 steps euler：frames |dx| 0.0073、|dy| 0.012、interframe 2.27 → **平滑影片**
  - 8 steps res_multistep：|dx| 0.0085、|dy| 0.014、interframe 2.63、final x_v rms 1.143 → **平滑**
  - 我們：4 steps euler |dx| 0.0373、|dy| 0.0441、interframe 31.3、final x_v rms 1.94；8 steps res_multistep |dx| 0.0375、|dy| 0.0458、interframe 35.0、final x_v rms 2.19；**v1 attn 也一樣**（interframe 34.4）
  - **所以：pipeline 的「構件」都對（逐層 parity 1e-2 級、final layer 2e-3、audio 1.3e-2），但 50 層累積差異令 video 的 velocity/軌跡偏離到 0.8 → 品質不合格。**

---

## 4. 端到端 orchestrator（實測）

### 4.1 元件（全部在 B70；owner venv 唯讀）

| Stage | 實作 | 工具 | 實測時間 |
|---|---|---|---|
| TE | `p6_te.py`：ComfyUI `MiniMaxH3Tokenizer` + `comfy.sd.CLIP`（Qwen3-VL 32B int8，50層，xpu bf16）| owner venv | load **24.5 s**（冷；第二次 3.3 s）；encode 30-token **2.45 s**（20-token 2.87 s） |
| 條件詞 → hidden | `p6_embed_batch(kind=2)`：condition_proj（bf16 GEMM）+ token_refiner×2（bf16 GEMM + dense attn + swiglu）+ final RMSNorm | libp6dit | **0.70 s**（60 rows） |
| layout | `p6_layout.PackedLayout` + `rope_cos_sin` + mod rows | Python | <1 ms |
| 輸入 patch embed | `p6_embed_batch(0/1)`：video/audio patch proj（fp32 kernel→bf16）| libp6dit | **22–24 ms/step**（兩者） |
| DiT | `p6_forward`：50 層 + final layer（S=4768）| libp6dit（omni） | **1.20–1.38 s/forward**（第一次含 JIT 1.31–1.50 s；final 10–13 ms） |
| sampler | Python：euler 或 res_multistep；simple sigma grid shift_v 12 / shift_a 3；audio_scale 4 carry | — | 4 steps euler 5.1 s；8 steps res_multistep 10.1 s |
| VAE video | ComfyUI `comfy.sd.VAE`（minimax_h3_video_vae_int8_convrot，xpu bf16）decode | owner venv | load 0.2–0.4 s；decode 39f 512×768 **7.7–9.7 s** |
| VAE audio | ComfyUI `VAE`（minimax_h3_audio_vae_fp32）decode | owner venv | load 0.2–0.4 s；decode **1.6 s** → (1,52000,2) 32 kHz |
| mux | PyAV：libx264 (yuv420p, crf 20) + AAC 32 kHz stereo；wav 另存 | owner venv av 19.0.2 | <1 s |
| **總計** | 上述整條（不計 TE load/encode）| | **27.8 s（4 steps euler）/ 32.5 s（8 steps res_multistep）**；若計 TE（冷 load+encode）：~55–60 s |
| v1 attention 選項 | `P5_ATTN=v1` | | 44.9 s/forward → 8 steps **357.6 s**（~6 min） |

### 4.2 輸出檔（工作樹 `samples/`）

| 檔案 | 內容 |
|---|---|
| `samples/p6_res8/xuan_xpu_p6.mp4` | 39 frames / 512×768 / 24 fps / 1.76 MB，8 steps res_multistep（shift 12/3），seed 1，含 audio（AAC）— **xuan-XPU pipeline 的第一片輸出**（品質：噪聲，見 §6）|
| `samples/p6_res8/xuan_xpu_p6.wav` / `timings.json` / `preview_000|019|038.png` | wav（32 kHz stereo）、timings（forward ms [1215..]，video VAE ms，…）、抽取的 preview 幀 |
| `samples/p6_euler4/xuan_xpu_p6.mp4` + previews + timings | 4 steps euler 版本（27.8 s）|
| `samples/p6_gold_ref/preview_*.png` | **ComfyUI gold**（官方 `apply_model` + 同一 sampler loop + 同一 VAE；同 prompt/seed/8 steps res_multistep）的 3 張 preview → 對照用（平滑影片）|

> 我們輸出的 preview PNG 與 gold 的 preview：統計上（frame 平均 / 標準差）相近（mean ~0.49/0.39/0.33），但相鄰像素差 0.037 vs 0.007、inter-frame 差 35 vs 2.6 → 我們是噪聲、gold 是平滑影像。

### 4.3 已知限制（end-to-end）

- **S 對齊**：omni sidecar 只對 `S%16==0` exact；S = Ltext + 2·audio_t + latent_t·(lat_h/2)·(lat_w/2)。39f 512×768 → 4608+130+Stext → 需要 `Ltext % 16 == 14`：我們選了一個 **30 token 的 prompt**（`…distant hills.`）→ S=4768=298·16 ✓；否則 fallback 到 v1（正確但 35× 慢）。
- **沒有 fl2va/ref2va（keyframe/ref blocks）**：p6_layout 有支援（cond / cond_audio / ref_img / ref_audio＋位置網格），但 orchestrator 只走 t2va 路徑；fl2va 需要 VAE encode 圖/影（未接）、ref2va 需要 audio VAE 的 encode + video/image VAE encode（未接）。
- **沒有 denoise mask / context window / PDD heads**（pdd_steps=1 這顆 checkpoint）。
- **音訊 carry / audio_scale 語意**：已按 ComfyUI `MiniMaxH3Model.forward`（audio src/out carry conversion）與 `ModelSamplingAV.audio_scale=shift_v/shift_a` 實作；
  註：音訊的 det 對照（final audio latent vs gold）是 **1.28e-2**（v1）/1.76e-2（omni）→ audio 路徑是可信的；video 不是。
- **v1 attention 沒有實測過全 8 steps 的品質改善**（結果與 omni 相同的噪聲，interframe 34.4）。
- **VAE decode 用 ComfyUI owner venv（torch-xpu）**，非我們 port；video VAE 是 int8 ConvRot（comfy_kitchen mixed_precision_ops）。

---

## 5. 效能總表（B70）

| 項目 | 數字 |
|---|---|
| DiT load（50 blocks + final + cond weights，19.4 GB → XPU，stored-basis **不做 rotate**）| **9.0–14.3 s**（page cache 冷/熱不同）；舊 rotate 版 8.2–8.5 s（rotate 150 ms 已省）|
| p6 forward S=4768（50 層；omni attn）| **1.20–1.38 s**（~24–28 ms/層；Phase5 S=4096 997 ms、S=8192 2325 ms → 符合 superlinear attention 趨勢）|
| final layer（S=4768）| 10–13 ms |
| text cond embed（condition_proj+refiner 2 blocks，60 rows）| 0.70 s（第一次 ~0.9 s）|
| input embed（patch proj；video 4608×96 + audio 130×32 → 5376）| 22–24 ms |
| sampler：4 steps euler | 5.1 s（1.3 s/step） |
| sampler：8 steps res_multistep | 10.1 s |
| v1 attention（P5_ATTN=v1）| forward 44.7–44.9 s（~0.93 s/層 → 8 steps 357 s）|
| video VAE decode（39f 512×768） | 7.7–9.7 s |
| audio VAE decode | 1.6 s（52,000 samples，32 kHz）|
| TE（Qwen3-VL 32B int8, xpu）| load 24.5 s（冷）/3.3 s（熱）；encode 2.45 s |
| 全程（不含 TE）| 27.8 s（euler 4）/ 32.5 s（res 8）|

---

## 6. 品質、限制、已知問題

1. **影像品質＝噪聲（不合格）**：`samples/p6_res8/xuan_xpu_p6.mp4` 已能解碼出 39f 512×768＋音訊，相鄰像素差 0.037、inter-frame 差 35（噪聲），gold 同設定是 0.007 / 2.6（平滑）。**這不是「第一片可用的影片」**——是「第一片 xuan-XPU pipeline 產物」，品質不合格。音訊路徑（audio latent relL2 1.3e-2 vs gold）是對的。
2. **原因分析**（已定位到數值差異的累積，不是某個 stage 的 bug）：
   - per-layer isolated parity（vs ComfyUI int8 gold）：v1 0.9e-3–1.5e-2、omni 1.2e-3–2.1e-2（layer0 例外 5.1e-2）→ 每層都對到 1e-2 級。
   - 但 50 層 chain 累積 → hidden relL2 0.05–0.087；hidden 的誤差集中（top 100 rows 72% 能量；text row 16 rel err 2.25、row 24 0.39；outlier dims absmax 2.8e6、top-10 dims 28% 能量）。
   - final head 對 hidden 誤差很敏感（ε=5% random → velocity 13%；我們的誤差結構 → velocity 0.79–0.85）→ video velocity 差 0.8（cos 0.70）。
   - omni attention sidecar 在 S=4768 的精度（3.7e-2 vs fp32；gold SDPA 6.5e-3）是 layer-0 的額外誤差來源；v1 把 layer0 拉到 5.3e-3，但全 chain 品質沒救回來（v1 也噪聲）→ 不是單一 attention 的問題。
3. **已修的 Phase 3–5 ConvRot 權重基底語意 bug**（§3.2）：stored 權重已在旋轉基底；舊 code 再旋轉一次 = 錯的 operator。修正後 layer0 由 1.10→5e-3~5e-2。**副作用**：Phase 3–5 的「vs fp32 reference」數字是與錯的 operator 的參考比對（自洽但語意不同）；`XPU_PORT_PHASE3/4/5.md` 的 parity 結論「kernel 實作本身」仍有效（prologue、GEMM scale、attention 的實作正確），但「block 輸出 vs 真實模型」的絕對值需以本階段 gold 對照為準。
4. **omni sidecar 精度隨 S 變差**（phase-4b：S=1024 random 9.9e-3 → S=4096 1.9e-2；本階段 S=4768 real 3.7e-2）→ 大 S 時精度問題（flash attention 的 softmax/累加精度）。v1 較精確但慢（45 s/forward）。
5. **res_multistep 最後一步**：ComfyUI `if sigma_down == 0 or old_denoised is None: Euler`；我們的 replica 一開始漏了 → 最後一步爆炸（x_v rms 99.9）。已修（p6_run.py 與 gold replica）；修後 8 steps res x_v final rms 2.19（gold 1.14）。
6. **TE 的 checkpoint key 前綴**（`qwen3vl_32b.transformer.`）與 refiner 無 rope 的細節是本階段對照出來的（ComfyUI 邏輯）。
7. **owner venv 唯讀**：無修改；`pip` 沒動。
8. **無 engine reset、無 segfault**；owner 容器健康（open-webui healthy、artex、juice-shop 沒停）。

---

## 7. 檔案清單（本階段新增/修改）

| 類型 | 路徑 |
|---|---|
| 新增 | `xpu/phase6/p6_dit.cpp`（ctypes library：cond path + PackedLayout zone + stage debug）|
| 新增 | `xpu/phase6/p6_layout.py`（PackedLayout/positions/sigmas）|
| 新增 | `xpu/phase6/p6_te.py`（TE stage：owner venv ComfyUI Qwen3-VL）|
| 新增 | `xpu/phase6/p6_run.py`（orchestrator：sampler loop + VAE + mp4/wav）|
| 新增 | `xpu/phase6/p6_build.py`（準備 /tmp 源碼）|
| 修改 | `xpu/src/p5_dit_run.cpp`：`load_rot_weight` 加 `P6_WEIGHT_ROTATE` 開關（預設 stored-basis）；`launch_final_modulate` text rows `mr<0` OOB 修正 |
| 修改 | `docs/PORTING_XPU.md`：加第六階段一行指標 |
| 新增 | `XPU_PORT_PHASE6.md`（本文件）|
| 產物 | `samples/p6_res8/`（xuan_xpu_p6.mp4、wav、preview_000/019/038.png、timings.json）、`samples/p6_euler4/`、`samples/p6_gold_ref/`（gold preview）|
| 修改（B70 /tmp only，不進 repo）| `/tmp/xuan-xpu-p6/{src,build,te_39f_30tok,dumpall,gold_pipeline,out_*}`；無 owner venv 改動 |

**授權標示**：
- `xpu/phase6/*`（`p6_dit.cpp`、`p6_layout.py`、`p6_te.py`、`p6_run.py`、`p6_build.py`）：**原創 Apache-2.0**（xuan-xpu-port）。p6_layout 的 PackedLayout 語意依 ComfyUI `comfy/ldm/minimax/model.py` 的行為（GPL-3.0，只讀參考；**原創重寫**，不複製 ComfyUI 代碼）；p6_te 用 owner venv 的 ComfyUI `comfy.sd.CLIP`/`MiniMaxH3Tokenizer` 模組（GPL-3.0 軟體，只 import 使用，不複製）；sampler 公式（res_multistep）依 ComfyUI `comfy/k_diffusion/sampling.py`（GPL-3.0，只讀語意；重寫）。
- 沿用 Phase 3/4/5 檔案：授權不變（`xpu_i8_gemm.cpp`、fused_prologue_esimd、adaln_xpu、attn_*、p5_*）。
- `omni_xpu_kernel` lgrf_sdp sidecar（owner venv 內的 `.so`，Apache-2.0）：runtime dlopen（原樣）。
- owner venv（torch 2.15.0+xpu、comfy_kitchen、comfy 0.30.2 vendor）與模型：**只讀**；未修改、未安裝套件。
- 無 git commit；working tree 保留。

---

## 8. 下一步（建議）

1. **縮小 video velocity 的累積差異**（首要）：目標是讓 video velocity 與 gold 的 relL2 從 0.79 降到 <0.1。方向：
   - 把 omni attention 的精度拉回（S 大時 3.7e-2）→ 用 v1（精度好但 45 s/forward）或修 sidecar；layer0 用 v1 可到 5.3e-3。
   - 檢查 outlier rows/dims：text rows 16/24 的誤差（rel err > 1）是如何來的（bf16 舍入？int8 量化？attention softmax 精度？）— 可能要對 outlier rows 用更高精度（例如 skip int8 / 用 f32）。
   - 與 ComfyUI gold 做逐 stage 更細的對照（attention logits、rope 表、SDPA 精度）：我們只有 block0 的 stage dump。
2. **確認 gold 自己的數值 vs fp32**：跑一次 dtype fp32 的 ComfyUI model（或 fp32 參考 chain）量 gold-vs-fp32 hidden error，判斷「0.05 相對誤差的 hidden 是否還能有好影片」。
3. **更多 steps**：8 steps res_multistep 與 euler 都試過；可試 12 steps / ddim / dpmpp_2m 或 KSampler 官方參數。
4. **fl2va/ref2va**：接 keyframe 的 VAE encode（video VAE encode 影像/frames）與 ref blocks（audio VAE encode + image/video encode）；PackedLayout 已有支援。
5. **S 對齊 / prompt 長度**：做自動 padding 對齊（Ltext mod 16），或用 S%16 檢查 + 警告；S 大時考慮 v1 或 chunked attention。
6. **效能**：DiT load 9–14 s（可以 mmap/pread 分批）、TE load 24.5 s（可重用 process）；v1 attention 慢（45 s/forward）→ 只做對照用。
7. 若要交付「好品質影片」，先解 §8.1；最後再做 1344×768 124f（S≈149k，dense attention 不可行，需 chunked/Spark，phase-4/5 已有規劃）。

---

## 9. 附錄：實測 log 摘要（原始 log 在 B70 `/tmp/xuan-xpu-p6/`）

- **TE**：`checkpoint loaded 0.1 s`、`CLIP (Qwen3-VL 32B int8) on xpu: 24.5 s`（冷）/3.3 s（熱）、`encode 2.45 s cond=(1,30,5120) tags=(30,)`。
- **layout parity**：`seq_len 4768`；`position_ids max abs diff 0.0`；segments / img_pos / audio_pos 全等。
- **cond parity**：video_patch_proj 1.6582e-3；audio_patch_proj 1.7220e-3；condition_proj+token_refiner `lib vs fp32 ref 5.827e-3、gold vs fp32 ref 5.705e-3、lib vs gold 5.858e-3`。
- **basis fix 前**（rotate 模式）：layer0 1.1031（old）、gold-vs-fp32 block0 1.1013。
- **basis fix 後**（layer dump；omni）：0: 5.19e-2、1: 2.11e-2、19: 2.93e-2、23: 3.08e-2、28: 5.21e-2、33: 0.1058、38: 0.1293、43: 0.2974、46: 0.2017、47: 0.176；final hidden 0.0869；v1 final hidden 0.0499。
- **isolated（gold-in → block L → gold-out）**（omni）：5.07e-2 / 8.24e-3 / 9.40e-3 / 2.26e-3 / 1.18e-3 / 4.13e-3 / 5.08e-3 / 1.59e-2 / 2.06e-2 / 8.37e-3 / 1.51e-2 / 2.09e-2（layer 0,1,2,5,10,19,25,30,35,40,45,49）；v1：5.27e-3 / 6.27e-3 / 2.45e-3 / 1.43e-3 / 8.93e-4 / 2.24e-3 / 3.25e-3 / 8.25e-3 / 1.05e-2 / 5.69e-3 / 9.81e-3 / 1.53e-2。
- **block0 stages（omni）**：qkv 6.1e-3（vs gold）、h quant 1.25e-2、postrope qkv 5.2e-3（vs fp32）、attn out 3.72e-2（vs SDPA on xp qkv 3.66e-2；gold attn vs fp32 6.5e-3）、delta1 3.02e-2、x1 2.46e-2、fc1 2.65e-2、delta2 5.21e-2、x2 5.07e-2。
- **final layer standalone**（gold 的最終 hidden）：video rows relL2 2.12e-3、cos 0.99998。
- **敏感性**：hidden noise ε 0.01→velocity 2.60e-2；0.05→0.1295；0.087→0.2245。
- **gold pipeline**（ComfyUI `apply_model`，同 prompt/seed）：euler4 frames |dx| 0.0073 |dy| 0.012 interframe 2.27（x_v 0.976→0.932→0.842→1.163）；res8 |dx| 0.0085 |dy| 0.014 interframe 2.63（final x_v 1.143）。
- **ours**：euler4 |dx| 0.0373 |dy| 0.0441 interframe 31.3（x_v 1.004→1.012→1.055→1.941）；res8 |dx| 0.0375 |dy| 0.0458 interframe 35.0（x_v 1.002→…→1.186→2.188）；v1 res8 interframe 34.4；audio x_a 軌跡 4.054→4.210→4.591→7.892 vs gold 4.056→4.213→4.597→7.871。
- **timings**（out_fixed_res8）：dit_load 9.0 s；text_refiner 0.70 s；forward_ms [1215.5, 1203.0, 1201.6, 1200.7, 1199.8, 1200.6, 1202.9, 1206.2]；final_ms ~10–13；sampler 10.1 s；video_vae_decode 7.7 s；audio_vae_decode 1.6 s；total 32.5 s。
- **p6_te**：load 24.5 s（冷）→ encode 2.45 s → cond (1,30,5120) fp32（存 bf16 = cond.bf16）。
- 量化模擬（torch）：我們 recipe（H 旋轉 → per-row int8，clamp ±127 → GEMM with stored int8 w + w_scale）vs fp32：4.08e-3；vs gold qkv：4.48e-3；gold vs fp32：1.84e-3。
- xpu-smi：全程無 reset；owner 容器無停。
