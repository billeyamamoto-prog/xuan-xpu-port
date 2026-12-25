# XPU 第五階段：50 層 H3 DiT forward（真實 checkpoint）與完整影片 pipeline 元件盤點

日期：2026-12-21 · 執行者：xuan-xpu-port worker（worker `task_b918fdb93ed8`）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_POC.md`（一）、`XPU_PORT_PHASE2.md`（二）、`XPU_PORT_PHASE3.md`（三）、`XPU_PORT_PHASE4.md`（四 / 4b）、`docs/PORTING_XPU.md`。
本文件所有數字皆在同一天、同一張 B70（Arc Pro B70 32GB）實測，並標明設定與精度/融合差異。

---

## 0. 摘要（TL;DR）

本階段用真實 pruned INT8 ConvRot checkpoint
`minimax_h3_ref2va_pruned_int8_convrot.safetensors`（20.97 GB）把 Phase 3/4 的單一 block
擴成**完整 50 層 DiT forward**，並接上 **final layer**（norm/adaln/video_out/audio_out）；另完成
**完整影片 pipeline 的元件盤點與接入設計**（Qwen3-VL TE、video/audio VAE、sampler/conditioning/latent/mp4）。

| 項目 | 狀態 | 正確性（B70 實測） | 效能 / 記憶體（B70 實測） |
|---|---|---|---|
| **checkpoint 盤點** | 50 個 block（387.36 MB/block → **19.37 GB 全部 weights**）、`adaln_t_table`、`rope.inv_freq`、`final_layer.*`、`video_patch_proj`/`audio_patch_proj`、`condition_proj`、`token_refiner`（2 block，1.54 GB） | — | B70 32 GB **可以 50 層全 resident**：峰值 GPU memory **19.78 GB（S=1024）**、24.0 GB（S=21504）；載入 **8.17–8.46 s**（19.37 GB 從 disk、含 150 ms rotate） |
| **XPU 權重 ConvRot 旋轉** `p5_weight_rotate.cpp` | 已實作（ESIMD，in-place，載入時 1 次） | vs Phase 3 torch 旋轉 `b0_wqkv_rot.i8`：**0.0133 % int8 元素不同**（RNE 邊界）、scale max rel err **1.1e-6** | qkv（115.6 MB, 21504×5376）warm 0.78–1.75 ms（132–296 GB/s）；50 層全部旋轉 **150 ms**（含在 load 內） |
| **50 層 DiT forward** `p5_dit_run.cpp` | 已實作（多層 loop、共用 buffers、oneDNN primitive cache 重用、t_emb 每次 forward 算一次、每層 per-layer AdaLN） | 3 層 chain vs fp32 ref：S=64 **3.283e-2 / 4.025e-2 / 6.810e-2**；S=1024 **3.342e-2 / 3.605e-2 / 5.688e-2**（與 Phase 3/4b 單 block 3.39e-2–3.59e-2 同級）；**isolated（每層從 ref 自己的輸入）全 50 層 relL2：S=64 4.57e-3–4.45e-2（mean 1.37e-2）；S=1024 4.87e-3–5.32e-2（mean 1.44e-2）** | **S=64 50 層 55.47 ms（1.109 ms/層）**；**S=1024 224.14 ms（4.483 ms/層）**；S=4096 996.99 ms（19.94 ms/層）；S=8192 2325 ms（46.50 ms/層）；S=21504 9279.9 ms（185.6 ms/層）— 皆 median，no reset |
| **50 層 chain 逐層累積** | 已量 | chained 50 層 vs fp32 ref：S=64 **relL2 1.265**（ref absmax 1.80e5）、S=1024 **0.952**（ref absmax 2.48e5）— **不是各層 bug**：isolated 全 50 層都在 1e-2 級；係合成隨機輸入（std 0.6）令 residual stream 逐層放大（rms 0.6 → 47 → 10324 @S=64）加上 int8 量化噪聲累積（詳 §4.4） | — |
| **Final layer**（RMSNorm bf16 中間舍入 + final adaln f16 [10752,8] + video_out [96,5376] / audio_out [32,5376] fp32） | 已實作（kernel） | standalone（`final_x.bf16`）：video_out **relL2 3.345e-3**（vs fp32 ref）、**4.162e-4**（vs bf16-emulated ref）；audio_out **3.465e-3**、**4.172e-4**；50 層+final 於 S=64 輸出 velocity 形狀 **video [24,96]、audio [32,32]**（finite）；S=1024 **[504,96]、[512,32]** | final layer 2.30–2.56 ms（S=64）、3.35–4.07 ms（S=1024）|
| **完整影片 pipeline 元件盤點 / 接入設計** | 完成盤點與設計（§7；**無 PoC 實作**，只列可重用/要 port 的清單與最短路線里程碑） | — | — |
| **Sampler/latent PoC** | **未做**（時間用於 50 層核心與 correctness）；只寫清單與規格 | — | — |

**一句話**：50 層（真實 checkpoint，19.37 GB 全 resident）在 B70 上跑得起來且**每一層都與 fp32 參考 parity 相同**
（isolated relL2 全 50 層在 1e-2 級，S=1024 每層 4.48 ms）；final layer 與 velocity 形狀輸出也已有 parity。
chain 50 層與 fp32 參考的 relL2 在合成隨機輸入下會累積到 ~1（見 §4.4，屬量化噪聲在 OOD 輸入上的累積，非 kernel bug）。
剩下的是 pipeline 其餘元件（TE / VAE / sampler / layout / mp4）— 已盤點、下一步應以「Python/ComfyUI orchestrator 呼叫
xuan-XPU DiT」為最短路線（§7）。

---

## 1. 環境與驗證

| 項目 | 值 |
|---|---|
| GPU | Intel(R) Arc(TM) Pro B70 Graphics 32GB（BMG G31）— 全程開機，**無 engine reset**（dmesg 無新 xe 事件；最後一次 reset 是 Phase 4 20:43 的舊事），owner 容器（open-webui、artex、juice-shop）未停/重啟 |
| oneAPI | DPC++ 2026.2.1（`/opt/intel/oneapi/setvars.sh`）；dnnl 2026.1.1（`/opt/intel/oneapi/dnnl/2026.1`，`libdnnl.so.3`） |
| 對照 | `/home/imbelliz/h3-intel/.venv-xpu/bin/python`（torch 2.15.0+xpu；只讀，`)未修改`） |
| 模型 | `/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors`（20.97 GB）；TE/VAE 盤點用同目錄 `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors`、`vae/minimax_h3_video_vae_int8_convrot.safetensors`、`vae/minimax_h3_audio_vae_fp32.safetensors`（只讀 header） |
| B70 工作目錄 | `/tmp/xuan-xpu-p5/`：`src/`（xpu/src 同名檔 + p5_*）、`phase5/`（build_p5.sh、run_p5.sh、make_p5_real.py）、`build/p5_dit_run`、`real64/`、`real1024/`、`real4096/`、`real8192/`、`real21504/`、`p5_results.log`、`mem_sampler*.txt` |
| 建置 | `bash phase5/build_p5.sh /tmp/xuan-xpu-p5/build`（見 `xpu/phase5/build_p5.sh`；`icpx -fsycl -O3 -std=c++20 -I src src/p5_dit_run.cpp -o build/p5_dit_run -I $DNNL_INC -L $DNNL_LIB -ldnnl -Wl,-rpath,$DNNL_LIB -ldl`） |
| 資料參考（owner venv 唯讀） | `phase5/make_p5_real.py`（原創；同 Phase 3 模式）：輸出參考至各 `real{S}/` |

### 重現指令（B70）

```bash
# 0) 準備工作目錄
mkdir -p /tmp/xuan-xpu-p5/{src,phase5,build}
scp xpu/src/{xpu_i8_gemm,fused_prologue_esimd,adaln_xpu,attn_dense_sycl,attn_flash_sycl,attn_dense_fast,\
attn_dense_fast32,attn_omni_bridge,p5_weight_rotate,p5_safetensors,p5_dit_run}.cpp xpu/src/p5_safetensors.hpp \
    b70:/tmp/xuan-xpu-p5/src/      # p5_safetensors.hpp 是 .hpp（無 .cpp）
scp xpu/phase5/{make_p5_real.py,build_p5.sh,run_p5.sh} b70:/tmp/xuan-xpu-p5/phase5/

# 1) 參考資料（owner venv 唯讀；輸出 /tmp/xuan-xpu-p5/real64 等）
cd /tmp/xuan-xpu-p5
PY=/home/imbelliz/h3-intel/.venv-xpu/bin/python
P5_LAYER_DUMPS=1 P5_DIR=$PWD/real64   P5_S=64   P5_NLAYERS=50 P5_N_REF=50 $PY phase5/make_p5_real.py   # ~27 s
P5_LAYER_DUMPS=1 P5_DIR=$PWD/real1024 P5_S=1024 P5_NLAYERS=50 P5_N_REF=50 $PY phase5/make_p5_real.py   # ~75 s
for S in 4096 8192 21504; do mkdir -p real$S; P5_DIR=$PWD/real$S P5_S=$S P5_NLAYERS=3 P5_N_REF=0 $PY phase5/make_p5_real.py; done  # 只輸入

# 2) 建置
source /opt/intel/oneapi/setvars.sh
bash phase5/build_p5.sh /tmp/xuan-xpu-p5/build

# 3) 量測（全部序列；或個別指令）
bash phase5/run_p5.sh > p5_results.log 2>&1
# 個別：P5_DIR=... P5_NLAYERS=50 ./build/p5_dit_run layers-bench   # 也支援 layers-check, isolated-check,
#       final-check（P5_FINAL_NO_LAYERS=1 為 standalone final_x.bf16 測試）、forward、rotate-check
# 完整原始 log：xpu/phase5/p5_results.log
```

> 註 1（**一次 CPU 端 segfault**）：跑 `run_p5.sh` 的序列時，S=4096 的 `layers-bench` 在**印完最後一行之後**（程式 teardown）
> 出現一次 **CPU segfault**（dmesg：`p5_dit_run[264467]: segfault ... error 14 likely on CPU 2`，22:29:50）。
> 同一指令之後單獨重跑 5 次都 exit 0，無法重現；Phase 4 也出現過同型的 `build_p3` CPU segfault（21:18，報告已記）。
> 沒有 GPU fault / 沒有 engine reset。該次輸出（S=4096 median 996.99 ms）與單獨重跑一致（996.83 ms）。
> 位置在程序結束時，懷疑是 SYCL/Level-Zero/oneDNN teardown 的既有間歇問題（與本階段 kernel 無關的推測，未定位）。
>
> 註 2：B70 22:29 時 free RAM 只有 ~3 GB（buff/cache 24 GB），但不能確定與 segfault 有關。

---

## 2. checkpoint 盤點（真實檔案的 keys / shapes / dtypes）

用 `p5_safetensors.hpp`（mmap/pread，不整檔讀入）與 python header 讀取；`minimax_h3_ref2va_pruned_int8_convrot.safetensors`
（932 keys + `_metadata` 空）總 data bytes 20,970,284,192（20.97 GB）：

| 類別 | dtype / shape | 說明 |
|---|---|---|
| `blocks.L.attn.qkv_proj.weight` | I8 [21504,5376] + `.weight_scale` F32 [21504,1] | 每層 115.6 MB |
| `blocks.L.attn.out_proj.weight` | I8 [5376,7168] + scale F32 [5376,1] | 38.5 MB |
| `blocks.L.mlp.fc1.weight` | I8 [28672,5376] + scale F32 [28672,1] | 154.1 MB |
| `blocks.L.mlp.fc2.weight` | I8 [5376,14336] + scale F32 [5376,1] | 77.1 MB |
| 每個 linear 的 `comfy_quant` | U8 [72]（JSON：`{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}`） | ConvRot G=256、tensorwise int8 |
| `blocks.L.norm1.weight`, `norm2.weight` | BF16 [5376] | RMSNorm |
| `blocks.L.attn.q_norm.weight`, `k_norm.weight` | BF16 [128] | per-head QK RMSNorm |
| `blocks.L.adaln_proj.linear.weight` / `.bias` | **F16** [96768,8] / F16 [96768] | **curve-form**（K=8）；96768 = 6×3×5376（chunk 6 × modality 3）|
| `adaln_t_table` | F32 [1025,8] | curve 基準表（全域一張） |
| `rope.inv_freq` | F32 [16] | 3 軸 × 16 → rot_dim 96 |
| `final_layer.norm.weight` | BF16 [5376] | final RMSNorm |
| `final_layer.adaln_proj.linear.weight` / `.bias` | F16 [10752,8] / F16 [10752] | 10752 = 2×5376 → 最終 adaln_out 只有 **1 modality × 2 (shift/scale)** |
| `final_layer.video_out.weight` / `.bias` | F32 [96,5376] / F32 [96] | **fp32 island**；96 = 24ch × patch 1×2×2 |
| `final_layer.audio_out.weight` / `.bias` | F32 [32,5376] / F32 [32] | fp32 island |
| `video_patch_proj.weight` / `.bias` | F32 [5376,96] / F32 [5376] | video patchify embed（24×2×2=96） |
| `audio_patch_proj.weight` / `.bias` | F32 [5376,32] / F32 [5376] | audio patch embed（32ch） |
| `condition_proj.weight` / `.bias` | BF16 [5376,5120] / BF16 [5376] | 文字條件（Qwen3-VL 5120）→ DiT hidden 5376 |
| `token_refiner.blocks.{0,1}.*` | BF16（2 個 refiner block，各 ~0.77 GB） + `final_norm` | **text token refiner**（2 層）；1.54 GB |
| `blocks.0..49` 之外 | — | **共 50 個 block（0–49）** |

**大小**：每個 block **387.36 MB**（qkv 115.61 + out 38.54 + fc1 154.14 + fc2 77.07 + adaln 1.74 + norm/QK 0.02 + scales 0.24）
→ **50 層 19.37 GB**。top-level 其他 1.60 GB（其中 token_refiner 1.54 GB）。
**本階段的 50 層 runner 載入的是 50 個 block + `adaln_t_table` + `final_layer.*`（~5.5 MB）；**
token_refiner / condition_proj / patch_proj / video_out以外的 pipeline 元件**尚未接**（屬下一階段，見 §7）。

**峰值規劃**：weights 19.37 GB + activations：S=1024 約 0.22 GB + omni scratch 0.06 GB + oneDNN scratch → 實測
峰值 19.78 GB（19,778 MiB，xpu-smi 取樣）。S=21504 實測 23,986 MiB（23.4 GB）也 fit 32 GB。
**50 層全 resident 在 B70 32 GB 可行**（實測）。

---

## 3. 實作

### 3.1 新檔案（全部原創，Apache-2.0）

| 檔案 | 說明 |
|---|---|
| `xpu/src/p5_safetensors.hpp` | 最小唯讀 safetensors reader：手寫 header JSON 掃描、`find()`/`numel()`、**`read_into()` 用 `pread`**。**不用 mmap**：實測 B70 上 mmap 的 cold page 第一次觸碰（透過 h2d memcpy 從 mapping 讀）115 MB 需 **8.4 s**（13 MB/s），`pread` 同檔只需 **0.105 s（1.1 GB/s）**（`dd` 448 MB 區塊 2.1–2.3 GB/s）；因此 loader 一律 `pread` 到 host buffer 再 `memcpy` 上 device（見 §6 限制）。 |
| `xpu/src/p5_weight_rotate.cpp` | **in-place ConvRot 權重旋轉** ESIMD kernel：一行一個 work-group（WG=8 ESIMD work-item；`simd<float,256>` per group；`ROUNDS_MAX` bucket 1/2/4/8/16/20），讀 `int8 weight` + 每-channel `weight_scale` → f32 dequant（`v = raw; v *= scale`）→ radix-4 FWHT（GS=256、`*1/16`，與 activation prologue 同一 `radix4_stage`/`rotate_scale`）→ row absmax（SLM + group_barrier）→ `scale=max(absmax/127,1e-30)` → `rnde`→clamp[-127,127] → `block_store<int8>`（原 buffer，逐行安全）。呼叫 `launch_weight_rotate_i8(w_q, w_scale, out_scale, N, K, &q)`；H3 的 K 都 ≤14336（ROUNDS_MAX ≤ 8）。 |
| `xpu/src/p5_dit_run.cpp` | Phase-5 driver：**多層 runner**（`run_block` 用 phase-3 的 fused prologue / oneDNN i8 GEMM / QK RMSNorm+RoPE / omni attention / gated residual；每層 `adaln_linear_f16`+`adaln_split6`，`adaln_curve_lookup` 只在每次 forward 算一次 `t_emb`）、**chunked launches**（QK rope 依 `98304/(2·H)` rows 分塊；prologue 依 8192 rows 分塊 → 單一 launch ≤65536 work-items 以避免 B70 `>98304` 的已知偶發問題；S=21504/8192 實測正常）、**final layer**（見 §3.3）、資料載入（`load_weights` 全部 50 層 h2d + rotate；`nlayers` 可選 3…50）、commands：`rotate-check`、`layers-check`、`layers-bench`、`isolated-check`、`final-check`、`forward`。`P5_ATTN=omni`（預設；S%16==0 走 omni bridge，否則 fallback v1）/ `P5_ATTN=v1`。 |
| `xpu/phase5/build_p5.sh` | 建置腳本（見上）。 |
| `xpu/phase5/make_p5_real.py` | Python 參考：從 checkpoint 讀（只讀）建輸入（x bf16 std 0.6 seed 20261221；seg；t_vals；ttable；cos/sin；`rope.inv_freq`）與 **torch fp32 chain 參考**；寫 `ref_layer{L}.f32`（0,1,2,49）、`ref_in{L}.bf16`（per-layer isolated）、`ref_final_{video,audio}.f32`、`ref_*_bf16mod.f32`、`ref_standalone_*`、`final_x.bf16`。 |
| `xpu/phase5/run_p5.sh` | 量測序列腳本（B70 /tmp/xuan-xpu-p5 下跑）。 |
| `xpu/phase5/p5_results.log` | 本報告所有數字的原始 log（162 行）。 |

### 3.2 多層 runner（`run_block`）

每層（`blocks.L.*`）：
```
adaln_linear_f16(te, blocks[L].adaln_w f16[96768,8], blocks[L].adaln_b, raw_adaln f32, M, 96768, 8)
adaln_split6(raw_adaln, mod6, M*3, 5376)            → 6 tables [M*3, 5376] bf16
  [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]
x → fused RMSNorm(norm1)+mod(shift_msa,scale_msa)+ConvRot(G256) → i8 + scale   (launch_fused_rmsnorm_mod_convrot_quant_i8, chunked)
  → oneDNN scaled INT8 GEMM(rotated wqkv, wqkv_scale) → qkv [S,21504] bf16
  → QK RMSNorm + split-half RoPE in place（rot_dim 96；chunked rows）
  → dense attention（omni sidecar bridge；S%16==0；否則 phase-4 v1 XMX kernel）→ attn [S,7168]
  → ConvRot(attn) → GEMM(wo, wso) → delta → x += delta*gate_msa[mod_row]   (gated residual kernel)
  → fused RMSNorm(norm2)+mod(shift_mlp,scale_mlp)+ConvRot → GEMM(wfc1) → fc1 [S,28672]
  → fused SwiGLU+ConvRot(fc1) → GEMM(wfc2) → delta → x += delta*gate_mlp[mod_row]
```
- **t_emb**（curve lookup）在每次 forward 只算一次（`adaln_curve_lookup(tvals, ttable, te, M, 8, 1025)`）；
  每層的 `adaln_linear_f16`（M×96768×8 f16 GEMV）+`adaln_split6` 是 per-layer（checkpoint 每層有各自的 adaln 權重）— 這也是
  「AdaLN tables 重用/只算一次」的實際含意：同一個 forward / 同一 step 內 M 個 unique t 的 tables 每層算一次（不是 per-token）。
- **oneDNN primitive cache**：4 個形狀（qkv/wo/fc1/fc2）→ 實測 log `hits=1596 misses=4 entries=4`（50 層 × 每層 8 個 GEMM 呼叫：4 個 layer×… 含 warmup；確實重用，misses=4 只在第 1 層第一次呼叫）。
- **共用 buffers**：x/qkv/attn/fc1/delta/qi8/qscale/mod_row/mod6[6]/raw_adaln/te/cos/sin/tvals/final_mod_row 一次配置，50 層共用；omni scratch 亦為 persistent。
- **perf**：S=1024 每層 4.483 ms（Phase 4b 單 block median 4.61–5.19 ms，含 adaln stage 0.032；本 runner 平均per-layer 包含 adaln，量級一致）。
  S=64 每層 1.109 ms（Phase 4b 1.12 ms）。
- **首次呼叫較慢**：新 process 的第一次 forward 含 kernel JIT / oneDNN 首次執行：S=64 第一遍 117.9 ms（2.36 ms/層）→ 之後 58 ms（1.16 ms/層）；S=1024 第一遍 345 ms（6.90 ms/層）→ 224 ms。報告的 median 是 warm（layers-bench 有 2 次 warmup）。

### 3.3 final layer（`final-check` / `run_final_layer`）

語意依 ComfyUI `comfy/ldm/minimax/model.py` FinalLayer 與 xuan `h3_modules.hip::final_modulate_to_f32_kernel`（只讀介面/語意）：
- `adaln_linear_f16(te, final_adaln_w f16[10752,8], final_adaln_b, raw_final f32, M, 10752, 8)` → raw [M, 10752] = [shift(5376) | scale(5376)]，行索引 = unique-t row（與 block 的 mod_row=3·t_row+tag 不同！final layer 用 t_row 本身）。
- `launch_final_modulate`：每 row 一個 64-thread WG；`rmsnorm_bf16 = bf16((v*rstd)*norm_w)`；`sc_bf16 = bf16(1 + scale)`；`prod = bf16(rmsnorm_bf16 * sc_bf16)`；`res = bf16(prod + shift)` → 寫 f32（**與 ComfyUI/xuan 的 exact BF16 中間運算一致**）。`video_out`/`audio_out` 是 fp32 island。
- `launch_final_linear`：`out[r,n] = bias[n] + Σ_k h[r,k] w[n,k]`（h f32 [rows,5376] × w f32 [96或32,5376]）；one work-item per (row, out col) — 對 24–512 rows 2.3–3.9 ms（不是瓶頸；未來可換 oneDNN fp32 GEMM/融合）。
- 那個 segment：video rows = seg 中 tag==0 的 rows（final mod row = row/3 = t_row）；audio rows = tag==2；text rows (tag==1) skip。輸出：video velocity [n_video_rows, 96] f32、audio velocity [n_audio_rows, 32] f32（= unpatchify/unpack 前的 patch-row 形狀；對應 24ch×1×2×2 的 video、32ch 的 audio）。

### 3.4 資料 / 參考（`make_p5_real.py`）

- 輸入：`x bf16 [S,5376]`（std 0.6，seed 20261221）、`t_vals=[0.37,0.83]`（M=2）、
  `seg=(0,8,1),(8,S/2,0),(S/2,S,5)`：mod_row = t_row*3+tag（tag 0=video、1=text、2=audio）→ text@t0、video@t0、audio@t1（tag 2）。
  cos/sin 由 phase-3 的合成 3 軸位置 × `rope.inv_freq` 得 [S,48]。
- 參考：torch fp32 chain（RMSNorm fp32 + fp32 mod（每層 adaln F16→float 的 fp32 linear）、fp32 matmul、QK RMSNorm+RoPE fp32、
  torch SDPA fp32、gated residual fp32）。**這是「無 activation quant 的 fp32 參考」**（int8 量化噪聲為已知差異量級 ~3e-2/block from Phase 3）。
  weights 是 checkpoint int8 × scale 的 fp32 dequant（unrotated basis）；沒有再量化。
- 每層 isolated 測試：`ref_in{L}.bf16` = 參考 chain 在層 L 之前的狀態轉 bf16；`ref_layer{L}.f32` = 該層 fp32 輸出 → `isolated-check` 每層獨立比對（把「實作是否正確」與「50 層噪聲累積」分開）。
- final layer 參考：`ref_final_video.f32`/`ref_final_audio.f32`（純 fp32 modulate）＋ `ref_final_*_bf16mod.f32`（bf16 中間舍入 emulation）；
  standalone 用 `final_x.bf16`（另一組 random bf16 [S,5376]）→ `ref_standalone_*`。
- 註：S=4096/8192/21504 只做輸入（`P5_N_REF=0`；只量測時間/記憶體，不跑 fp32 參考）。
- 註：`make_p5_real.py` 的 seg 與 Phase 3 的 `b0_seg` 不同（最後一段 tag 2 vs 3）；兩者經 attention 全體混合故 ref 數值不同（不是 bug；用 p3 seg 重算可**逐位重現** p3 的 `b0_ref_out.f32`，relL2 0.0 已驗）。

---

## 4. 正確性（B70 實測）

### 4.1 權重旋轉（rotate-check）

| 測試 | 結果 |
|---|---|
| XPU `p5_weight_rotate`（block0 qkv 21504×5376）vs Phase 3 torch `b0_wqkv_rot.i8` / `b0_wqkv_rot_ws.f32` | **15,321 / 115,605,504（0.0133 %）int8 元素不同**（RNE 邊界，類似 Phase 3 prologue 的 1/28672 級）；**scale max rel err 1.10e-6**、max abs 1.68e-8；FP32/BF16→INT8 的 FWHT 旋轉量級與 torch matmul 的差異僅是 fp32 求和順序的尾數 |
| rotate 效能 | warm in-place launch **0.78–1.75 ms**（132–296 GB/s；qkv 115.6 MB）→ 50 層全部旋轉 **150 ms**（含在 load 8.17–8.46 s 內） |

### 4.2 Multi-layer parity（layers-check；chain，vs fp32 ref）

| S | layer 0 | layer 1 | layer 2 |
|---|---|---|---|
| 64（3 層） | **3.2831e-02**（maxabs 171.8） | **4.0249e-02**（698.4） | **6.8098e-02**（728.5） |
| 1024（3 層） | **3.3422e-02**（370.4） | **3.6045e-02**（557.7） | **5.6877e-02**（559.9） |

（Phase 3 單 block：S=64 3.3875e-02、S=1024 3.5891e-02；Phase 4b：同。→ layer 0 相同量級；
layer 1/2 是噪聲再累積的結果（每層輸入已是 bf16 的上一層輸出，比 fp32 ref 多了一次 bf16 舍入）。finite=1。）

### 4.3 Isolated per-layer parity（全 50 層；`isolated-check`）

每層從 fp32 參考自己的輸入（bf16）獨立比對（避免噪聲累積遮蔽個別層錯誤）：

| S | 50 層 relL2 範圍 | mean | min / max | 每層時間 |
|---|---|---|---|---|
| 64 | **4.5695e-03 – 4.4544e-02** | 1.3727e-02 | min 在 layer 16、max 在 layer 49 | 1.11–1.18 ms（layer0 首次 65 ms） |
| 1024 | **4.8703e-03 – 5.3151e-02** | 1.4356e-02 | min 在 layer 16 / max 在 layer 49 | 4.53–4.69 ms |

→ **50 層每一層（0–49）的 kernel 實作都與 fp32 參考在量化噪聲量級一致**（≈1e-2）；沒有哪一層異常。
（個別層的 relL2 差異來自該層的 gate/scale 大小與 attention 的 bf16/omni 精度 — 例如 layer 49 relL2 較高 4.5–5.3e-2。）

### 4.4 Chain 50 層與 final layer

| 測試 | 結果 |
|---|---|
| chain 50 層 S=64 vs fp32 ref（`ref_layer49.f32`） | **relL2 1.2647**、maxabs 2.1144e+05、finite=1（參考自身 absmax 1.80e5、rms 10324） |
| chain 50 層 S=1024 vs fp32 ref | **relL2 0.95224**、maxabs 1.4264e+05、finite=1（參考 absmax 2.48e5） |
| final layer standalone（`final_x.bf16`, S=64） | video [24,96]：**3.3453e-03** vs fp32 ref；**4.1616e-04** vs bf16-emulated ref；audio [32,32]：**3.4645e-03** / **4.1717e-04**；finite ✓ |
| 50 層 + final S=64（`forward`） | video velocity [24,96] finite（vs fp32 ref relL2 1.0034）；audio [32,32] finite（1.0044）|
| 50 層 + final S=1024 | video [504,96] finite（0.99945）；audio [512,32] finite（1.0052）|
| final layer standalone（`final_x.bf16`, S=1024） | video [504,96]：**3.2944e-03** vs fp32 ref、**3.7997e-04** vs bf16-emulated；audio [512,32]：**3.3402e-03**、**4.1525e-04**；final layer 4.07 ms |
| `final-check` chain 50 層 + final（S=1024，vs 50 層 chain ref）| video 9.9945e-01、audio 1.0052e+00（與 `forward` 一致，噪聲已累積）|

**§4.4 的 chain relL2 ~1 的解釋（重要）**：
- 這不是任何一層的 bug（§4.3：全 50 層 isolated 皆在 1e-2 級）。
- 測試輸入是**合成的隨機 bf16（std 0.6，非訓練分佈的 latent）**；H3 block 的 gate/scale 在此 t 下會放大 residual stream：
  fp32 參考自己的 rms 從輸入 0.6 → layer0 後 47.5 → layer2 129 → layer49 10324（absmax 1.8e5 @S=64，2.48e5 @S=1024）。
  量化噪聲（每層 ~1e-2 相對）在這條 OOD 軌跡上逐層累積 → 最終 relL2 到 ~1（訊號與誤差同量級）。
- 若要宣告「真實 pipeline 下 50 層 parity」，需要拿真實 sampling 的 x_t/t（例如 ComfyUI 的 sampling 資料）或與
  ComfyUI 的 int8 XPU 執行結果對照；本階段**沒有**做（見 §6 限制、§8 下一步）。這屬「部分驗證」：
  per-layer 正確性由 isolated 全 50 層補位（4.6e-3–5.3e-2 vs fp32 ref），50 層 chain 的數值只作記錄。
- 另註：Phase 3 的單 block 參考也是同型的合成資料（rms 47）；答案是同一量級。

### 4.5 其它檢查

- finite：所有 50 層 isolated、chain、final 輸出皆 finite（`all_finite` 檢查）。
- `layers-check` layer0（S=64, 1024）與 Phase 3/4b 的 block-0 parity（3.39e-2/3.59e-2）同級 → 回溯相容。
- 無 engine reset、GPU 回 idle（xpu-smi util 0 %、568 MiB）；owner 容器健康。

---

## 5. 效能 / 記憶體（B70，median；xpu-smi 取樣峰值）

### 5.1 Load

| 項目 | 結果 |
|---|---|
| 50 層 weights load（pread + h2d + rotate）| **8.17–8.46 s**（19.37 GB；~2.3 GB/s；含 150 ms rotate；log 每次不同但都在 8.17–8.46 s） |
| 3 層 load | **0.51 s**（含 rotate 14 ms） |
| 單一權重 rotate warm | 0.78–1.75 ms（qkv 115.6 MB） |

> 8.4 s 是「page cache 幾乎沒命中」時的 disk 速度（dd 測 2.1–2.3 GB/s）；若檔案熱 cache 會更快。mmap 版本（第一次觸碰）
> 實測 8.4 s 只為 115 MB → 已改用 pread（見 §3.1）。

### 5.2 50 層 forward（warm median；`layers-bench`，2 warmup + iters）

| S | 50 層 total | per-layer | iters | peak VRAM（xpu-smi 取樣） |
|---|---|---|---|---|
| 64 | **55.47 ms**（min 55.36 / max 55.49） | **1.109 ms** | 5 | **19,380 MiB**（權重 19.37 GB + 小 activation） |
| 1024 | **224.14 ms**（223.82–224.54） | **4.483 ms** | 5 | **19,778 MiB**（19.8 GB）— 19.6 GB peak 時 weights 19.37 GB + act 0.22 GB |
| 4096 | **996.99 ms**（989.93–997.16） | **19.94 ms** | 3 | **20,396 MiB** |
| 8192 | **2,325.05 ms**（2323.99–2325.19） | **46.50 ms** | 3 | **21,208 MiB** |
| 21504 | **9,279.93 ms** | **185.60 ms** | 1 | **23,986 MiB** |

- oneDNN cache：`hits=1596 misses=4 entries=4`（S=64/1024）；S=4096/8192 `hits=1196 misses=4 entries=4`、S=21504 `hits=796`（iters 少）；**形狀只有 4 個，全部重用**。
- 第一次（cold）forward：S=64 117.9 ms → warm 55.5 ms；S=1024 345 ms → warm 224 ms（首次含 kernel JIT / oneDNN primitive create；報告 median 皆 warm）。
- `forward`（50 層 + final）：S=64 final layer 2.35 ms；S=1024 final layer 3.74 ms（final layer 本身在 S=1024 各次量測 3.35–4.07 ms）。
- 對照 Phase 4b（單 block, omni）：S=64 1.12 ms、S=1024 4.61–5.19 ms。**50 層 per-layer = 4.483 ms @S=1024**（含 adaln GEMV/split 0.03 ms 級）→ 一致（甚至略快於 4.61 的 median，因 dataset seg mod_row 不同）。
- S 放大時的 attention 仍是主要項：S=21504 的 omni attention（Phase 4b 量測）103 ms/layer（佔 185.6 的 55 %）；
  S=1024 attention 0.53 ms/layer（佔 4.48 的 12 %），其餘為 GEMM/prologue（fc1 ~1.0 ms、fc2 ~0.93、qkv ~0.81、qk rope ~0.85）。
- **實務規模提醒**：1344×768, 124 frames 的 video 有 latent_t=37、latent_h=48、latent_w=84 → video tokens = 37×48×84 = **149,184**（＋audio 207×2=414＋text）。
  Dense attention 在 S≈150k 的 FLOPs = 4·H·S²·D ≈ 6.4e14/layer → 以 omni 在 21504 的 128 TOPS 外推 ~5 s/layer → 50 層 ~250 s/step（×8–20 steps 太多）；
  所以真實 pipeline 必須用 sparse（xuan Spark）或 chunked attention（xuan `forward_body_chunked` / `attn_dense_wmma_qchunk`），**本階段未實作**
  （runner 目前只適合 S ≤ ~21504 的中等長度；S=21504 實測 9.3 s/forward）。

### 5.3 記憶體結論

- **50 層 resident 可行**：weights 19.37 GB + activation + scratch → 實測峰值 **19.78 GB @S=1024**、**23.99 GB @S=21504**（32 GB B70 容得下；剩 8–12 GB headroom）。
- 不須 offload。若要更大 S（如 S≈150k）必須 chunk（activation 太大：x 231 MB → S=150k 是 x 1.6 GB、qkv 6.4 GB、fc1 8.6 GB… 需 chunking + sparse attention）。
- 實測 xpu-smi：load 完成後 util 0 %、568 MiB idle（process 結束後）。

---

## 6. 限制、發現與提醒

1. **50 層 chain 的 fp32 parity 在合成輸入上是 ~1**（§4.4）：因 OOD 隨機 x 讓 residual stream 增長 1e4–1e5×，int8 噪聲累積；
   逐層 isolated parity 全 50 層 1e-2 級是正確性證據。要更貼近實務的驗證需用真實 sampling 的 x_t 或與 ComfyUI int8 路徑對照（下一步）。
2. **沒有實作 chunked/Spark attention**：真實 1344×768 124f → S≈149k tokens 的 dense attention 不可行（~250 s/step 只有 attention）；
   目前 runner 實際可用到 S≈21.5k（186 ms/層；9.3 s/forward 含 50 層）。xuan 的 `forward_body_chunked` + Spark（Phase 4 調研）是下一步。
3. **token_refiner、condition_proj、video/audio_patch_proj 未接**：本階段 50 層 runner 沒有做 patch embed / token refiner / condition；
   §7 的 pipeline 設計才包含。final layer 的 video/audio out 已經接並有 parity。
4. **oneDNN GEMM 是 s8×s8 的 scaled int8 matmul、activation quant 是 ConvRot（G256）**：與 xuan 的 tiled_a / fused gated residual epilogue
   不同（本 runner 是 plain row-major + 獨立 gated residual kernel）；效能數字因此是「GEMM + 獨立 kernel」，可再優化（fused epilogue）。
5. **load 8.4 s**：從 disk 讀 19.37 GB（page cache 冷）；以及 150 ms rotate。**mmap 的 cold-page 讀取慢**（115 MB 8.4 s）已改用 pread（§3.1）；
   若在其他機器上 file 不在 page cache，第一次仍 ~8–10 s。
6. **一次 CPU segfault（teardown，不可重現）**：見 §1 註 1（與 Phase 4 同型）；沒有 GPU reset。
7. **weight rotation 的數值**：XPU rotate 與 torch 的差 0.0133 % int8（RNE 邊界）→ 與 Phase 3 用 torch-rotated 權重的結果差異是噪聲級；
   XPU 的 rotate 是「dequant → float FWHT → requant」，與 torch 的 `(w*s) @ Hn.T` 的 fp32 求和順序不同（尾數）。
8. **AdaLN per-layer**：本 checkpoint 每層有不同 adaln 權重 → 每層要做 GEMV(m×96768×8)+split6（0.03 ms 級）；無法跨層重用 tables。
   `t_emb` 是 curve lookup 只做一次（M 個 unique t）。
9. **S 的非 16 倍數**：omni sidecar 只 exact 於 S%16==0；其他 S fallback 到 v1（正確但慢 ~50–70×）→ 實務 S 已是 16 倍數（149184 → 16 倍？149184/16=9324 ✓）。
10. **未 commit、未編進 CMake**（與 Phase 2–4 同：xpu/ 為獨立 build script）；owner venv 未修改（只讀）。

---

## 7. 完整影片 pipeline：元件盤點與接入設計（未實作，只盤點/設計）

### 7.1 ComfyUI H3 官方 pipeline 的實際元件（讀 vendor ComfyUI 原始碼與 minimax-h3-intel-xpu 文件，只讀）

B70 上有 `vendor/ComfyUI`（ComfyUI commit dec5d94 / v0.30.2）＋ owner venv（torch 2.15.0+xpu、comfy_kitchen + comfy_kitchen_xpu_runtime、
omni_xpu_kernel、comfy_aimdo_xpu_runtime…）＋ `minimax-h3-intel-xpu` 專案（已驗證的 one-card ComfyUI 路徑：1344×768 124f 8 steps
warm 464 s；參考的 graph（`examples/comfy_t2v.py`）是：UNETLoader → CLIPLoader(minimax) → VAELoader(video) → VAELoader(audio) →
MiniMaxH3ImageToVideo → BasicGuider → KSamplerSelect(res_multistep) → BasicScheduler(simple) → RandomNoise → SamplerCustomAdvanced →
VAEDecode → VAEDecodeAudio → CreateVideo → SaveVideo(mp4)）。

| 元件 | 檔案/位置（B70） | 大小 | 可重用 / 要 port |
|---|---|---|---|
| **DiT（50 層）** | `minimax_h3_ref2va_pruned_int8_convrot.safetensors` | 20.97 GB | **本階段已 port 到 XPU**（xpu/src/p5_dit_*；50 層 + final layer；parity §4）。**尚未**：patch_proj/condition_proj/token_refiner（text 條件）→ 下一階段補（BF16 權重，可用 oneDNN bf16 matmul 或 reuse）。 |
| **Qwen3-VL 32B text encoder** | `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors`（INT8 ConvRot，**50 層**，hidden 5120，vocab 151936，含 visual tower 27 blocks + deepstack_mergers + patch_embed、embed_tokens BF16 [151936,5120]）；tokenizer：ComfyUI `comfy/text_encoders/qwen25_tokenizer/`（vocab.json/merges.txt/tokenizer_config.json）＋ `minimax.py` 的 `MiniMaxH3Tokenizer`（`<Picture i>: `、`<Video k>: `、`<T.T seconds>`、vision 151652/151653、additional tokens 151669–151675；**不用 chat template**，raw text token ids；conditioning = 第 50 層的 hidden state，**無 final norm**；有 token tag：vision pad→0 (video)、text→1）。另有 nvfp4_awq 15.7 GB、qwen_2.5_vl_7b_fp8 9.4GB 版本。 | 27.14 GB int8 | **不 port（先）**：owner venv 的 torch 2.15+xpu / ComfyUI 已在 B70 跑過完整 H3（464 s warm）；**用 Python/ComfyUI 或 torch(xpu) 直接跑 TE**（先把 prompt→token ids→hidden states；`MiniMaxH3Tokenizer` 的 tok 缺口在 ComfyUI 的 SDCliP；用 torch XPU 跑 50 層 Qwen3-VL 會很慢，但一次性即可；且需 vision（fl2va/ref2va）時也走 ComfyUI）。要 port 的話：INT8 ConvRot linear + Qwen3-VL 的 GQA/rope/vision tower 是另一個大工程（~27k 行 xuan codecs/qwen3vl）。 |
| **Video VAE (decode)** | `vae/minimax_h3_video_vae_int8_convrot.safetensors` 2.81 GB int8 ConvRot（850 keys：`decoder.transformer_blocks.*` 36? 層、attn to_qkv/to_out、ff w1/w2、RMSNorm、`decoder.norm_out`、`decoder.proj_out` [3072,2048]、`decoder.register_tokens`/`mask_token`、patch_size=16, patch_size_t=4, in_ch=24, out_ch=3）、fp16 5.2 GB 版也有；`vae.py` 的 `MiniMaxH3VideoVAE.decode` 有 temporal chunking / `decode_tiled`（causal Conv3d + 3D 局部 attention 窗口 16×16 token × 5 latent frames，odd layers shift；deepstack） | 2.8–5.2 GB | **要 port（大工程）**：transformer blocks + Conv3d + upsampling + unpatchify；xuan `src/codecs/video_vae/` 的 HIP kernel 參考；或先在 XPU 上用 torch/ComfyUI 的 `VAEDecode`（comfy_kitchen_xpu_runtime 可能已有 XPU attention/SDPA；`vae.py` 的 `CausalConv3d` 用 comfy_kitchen 的 conv3d 融合 pad/norm）。**最短路線：先重用 ComfyUI 的 `VAEDecode` 節點**（同一個 vendor 環境），把 XPU DiT 的 latent 交給它 decode。 |
| **Audio VAE (decode/encode)** | `vae/minimax_h3_audio_vae_fp32.safetensors` 605 MB fp32（917 keys：`dec_in_proj` [2048,32,1]、`decoder.conv_pre` [1024,2048,7]、resblocks…（DAC-like：Snake activation alpha/beta、lowpass filter、upsample）、`latents_mean`/`latents_std` [32]）；音訊 latent 形狀 [B,32,2,T40]（40 Hz）→ wav（32 kHz? `audio_sample_rate`=32000）。 | 0.61 GB fp32 | **要 port（小）**：conv/resblock/Snake；或先用 ComfyUI 的 `VAEDecodeAudio`。xuan `src/codecs/audio_vae/` 有參考。**encode**：ref2va（reference audio）或 image-to-video 的 audio 條件需要（`_encode_ref_audio`）。 |
| **Sampler / scheduler** | ComfyUI `ModelSamplingAV`（flow matching：`sigma = time_snr_shift(shift, t) = shift·t/(1+(shift-1)·t)`，t = i/steps；shift_video **12.0**、shift_audio **3.0**（`MiniMaxH3SigmaShift` 預設）；audio 由 video sigma 經 `time_shift_sigma(sigma_v, shift_v, shift_a)` 閉式換算；`audio_scale = shift_v/shift_a`；KSamplerSelect **`res_multistep`**、BasicScheduler `simple`、SamplerCustomAdvanced（euler-style 的 flow velocity 積分）；`t = 1 - sigma`；audio latent 由 sampler 以 sigma 縮放並由 DiT 內部 inverse；`MiniMaxH3SigmaShift`/`MiniMaxH3FunControlPatch` 等節點；`extra_conds` 內建 `PackedLayout`；`minimax_token_tags`；視覺/音訊條件 timestep clamp：`VISUAL_COND_TIMESTEP=0.999`、`AUDIO_COND_TIMESTEP=1.0`）。 | 純 Python/數學 | **要 port（易）**：sigma grid/`time_shift_sigma`/scheduler（res_multistep、simple）、sampler loop（velocity: `x <- x - dt*v`，audio 按 ModelSamplingAV 的縮放）；`res_multistep` 演算法可在 ComfyUI `comfy/k_diffusion/sampling.py` 找到（GPL-3.0，只讀語意，重寫）；或先重用 ComfyUI。**本階段未做**。 |
| **Conditioning / packed layout** | `comfy/ldm/minimax/model.py` 的 `PackedLayout`：packed token 序列 `[text | cond rows | audio | video]`（t2va/fl2va）或 `[text | reference blocks | audio | video]`（ref2va）；segments + 3 軸位置網格（`_frame_grid`、`_video_t_spans`、`_video_grid`、`_audio_grid`；`_axis_from_sqrt_area`）；unique t 的 `t_row`/mod_segments（`t_row*3+tag`，tag 0 video/1 text/2 audio）；`text_token_tags`（vision pad=0）；`range(下 38 行)`；audio 位置（channel-major stereo；t 每 frame 遞增、w 固定兩端）；`video_latent_t(frame_count)=((n-5)//17)*5+2`、`align_frame_count`（17n+5）、`temporal_shape`、`audio_t=round(dur*40)`；`_frame_grid` 每 latent frame 的 2×2 patch row 數 `(lat_h/2)*(lat_w/2)`。 | 純 Python/數學 | **要 port（易）**：PackedLayout + position grids + token tags（可照上面的公式原創重寫，不抄 ComfyUI 代碼）；**可直接合併進本 runner 的 `seg`/`cos,sin`/`mod_row`/`final_mod_row` 輸入**（目前的合成格式就是它的簡化版）。另：`adaLN tables` 的 curve t_emb 已在 runner 內。 |
| **Latent 準備** | video latent [1,24,T_lat,H/16,W/16] f32、audio latent [1,32,2,T40]；`EmptyMiniMaxH3LatentAV`；noise：normal(seed)；`temporal_shape(length)`；`adapt_canvas`（768 short edge、768×1344 area cap、32 px 對齊）；`MiniMaxH3ImageToVideo` 的 keyframe（fl2va）與 `_encode_ref_audio`（audio VAE encode）；`MiniMaxH3AddGuide`/`ReferenceToVideo`（ref2va；VAE encode 圖/影）等節點。 | 純 Python | 部分可直接重用（ComfyUI）；XPU 側只需 copy 形狀/ dtype（bf16）。 |
| **輸出 mp4/wav** | ComfyUI `CreateVideo` / `SaveVideo`（codec auto, mp4）＋ PyAV（owner venv `av 19.0.2` 已裝）；`VAEDecodeAudio` → 音訊；`SaveAudio`。也可以用 `av`/ffmpeg 直接 mux（audio 32 kHz, video 24 fps, 124 frames 等）。 | 現成（PyAV/ffmpeg） | **重用**：不用 port；或用 python-av 寫 mp4（H.264/AAC）。 |
| **其他（upscaler_3d / latent upscale / LoRA / ref2va 等）** | xuan `src/codecs/upscaler_3d`、`latent_upscaler.py`、`minimax_h3_fl2va`/`ref2va` models、`loras/` | — | 可選（本階段先不做）。 |

### 7.2 最短到「生一片完整影片」的路線（建議）

**推薦：Python orchestrator + xuan-XPU DiT（C++ 以 ctypes/dlopen 呼叫）＋ ComfyUI/torch 承擔其餘元件**（不是全 port）：
1. **Stage 1（現在可做）**：在 B70 上用 **owner venv 的 torch/ComfyUI** 跑 `MiniMaxH3Tokenizer` + Qwen3-VL TE
   （或直接從 ComfyUI 的 `CLIP` 取 conditioning：`MiniMaxH3ImageToVideo` 節點內部已做 tokenization+TE，回傳 `conditioning`（hidden states + `minimax_token_tags` + minimax_payload 的 `layout` 等）；
   察看 `nodes_minimax_h3.py` 的 `MiniMaxH3ImageToVideo.execute` 看它到底回傳什麼 → 這就是我們 runner 需要的 `cond`）。這一步是純 torch（非我們的 DiT）。
2. **Stage 2**：把 layout/segments/positions/t_vals 從 ComfyUI conditioning/packed layout 轉成 runner 的格式
   （`seg`、`mod_row`、`final_mod_row`、`cos/sin`、`tvals`、`t_emb`）；**把 `condition_proj`（BF16 [5376,5120]）+ cond rows 做進 50 層 runner**（目前 runner 沒有 cond rows 的 patch embed；
   這一步要用到 `condition_proj`、`video_patch_proj`/`audio_patch_proj`、以及 text token 的 token_refiner（2 層 BF16））。
   → 對應要補的 xpu 元件：bf16 linear（oneDNN bf16 matmul，或利用現有 prologue + dequant int8 的做法）；RMSNorm/TE 等。
3. **Stage 3**：sampler loop（sigma grid shift_v=12/shift_a=3、res_multistep 或 euler）在 Python 或 C++ 呼叫 `p5_dit_run` 的
   `run_block`×50（per step）→ 得 velocity → x 更新（audio 用 ModelSamplingAV 的縮放）；latent 初始 noise（seed）與 audio/video 形狀由 `temporal_shape`/`adapt_canvas`。
4. **Stage 4**：VAE decode：先用 ComfyUI 的 `VAEDecode`（video）與 `VAEDecodeAudio`（audio）節點/torch（XPU）解 latent → frames + waveform；
   （再下一步才把 video VAE 的 transformer blocks/Conv3d port 成純 XPU kernel；audio VAE 較小可先 port）。
5. **Stage 5**：`CreateVideo`/`SaveVideo`（PyAV mp4）。
這條路線的瓶頸：TE（Qwen3-VL 32B int8 在 B70 torch XPU 上跑一次需要? 未知 — 參考 ComfyUI 464 s 總時、其中含 TE）與 VAE decode（torch XPU）。
如果延遲可接受，**最省工的是「Stage 1/4/5 用 ComfyUI，Stage 2/3 用我們的 C++ DiT」**；要全 XPU 純 C++ 則需 port TE（27 GB int8 Qwen3-VL 32B…最大工程）、video VAE、audio VAE、sampler。

### 7.3 里程碑（建議的下一階段）

- **P6a（DiT 完整化）**：補 `condition_proj`/patch embeds/token_refiner（BF16；可 simple SYCL/oneDNN bf16 或 reuse）、PackedLayout/position grids（可重用本 runner 的 seg 格式）、sampler（sigma grid + res_multistep/euler + audio sigma shift）→ 在 B70 上用 **合成 cond** 走完「50 層 + cond rows + final」的一次 sampling step（不含 TE/VAE）。
- **P6b（長序列）**：chunked attention（xuan `forward_body_chunked` 語意：KV 統計 chunk + 2-pass K/V quant）或 Spark 稀疏（Phase 4 §6 調研）→ 讓 S≈150k（1344×768 124f）之 dense/small 變 feasible；或先用 omni + chunked q（分塊 query）避免 O(S²) 記憶體。
- **P6c（VAD/audio 解碼）**：audio VAE decode 先 port（小）；video VAE decode 走 ComfyUI 先用，port 其次；mp4 mux 用 PyAV。
- **P6d**：TE：先直接呼叫 ComfyUI 的 CLIP/`MiniMaxH3ImageToVideo`（torch/xpu），XPU C++ port 列最後。
- **P6e**：與 ComfyUI 的 H3 真實輸出路徑對照（同 seed/prompt/latent）→ 端到端 parity。

---

## 8. 下一步（整理）

1. **pipeline 元件**：如上，最短路線＝Python/ComfyUI orchestrator（TE、VAE、mp4）＋ xuan-XPU DiT（C++）；先補 DiT 的 cond/patch/token_refiner/PackedLayout/sampler。
2. **長 S**：chunked attention / Spark（目前 S=21504 已 186 ms/層、9.3 s/forward；S≈150k 需 sparse/chunked）。
3. **50 層 parity 的實務版**：用真實 sampling 的 x_t（或 ComfyUI int8 XPU 的輸出）做對照；目前 per-layer isolated 全 50 層 1e-2 級、chain 在合成 OOD 輸入上 ~1。
4. **效能**：fused gated residual epilogue（xuan 的 in-GEMM 方案）、tiled_a、oneDNN scratchpad 明確傳入；final layer 的 linear 改用 oneDNN fp32 GEMM；GEMM 佔比最高（4.48 ms/layer 中 ~3.9 ms）。
5. 若要 standalone：把 omni sidecar 變成我們自己編的（Apache-2.0 原碼重編），或保留 runtime dlopen。`XPU_OMNI_SDP_PATH` env 仍未加（Phase 4 §16 已提）。

---

## 9. 檔案清單（本階段新增）

| 類型 | 路徑 |
|---|---|
| 新增 | `xpu/src/p5_safetensors.hpp`（safetensors reader，pread） |
| 新增 | `xpu/src/p5_weight_rotate.cpp`（ESIMD in-place ConvRot 權重旋轉） |
| 新增 | `xpu/src/p5_dit_run.cpp`（50 層 runner + final layer + commands） |
| 新增 | `xpu/phase5/make_p5_real.py`（參考資料產生；torch fp32 參考/isolated/final） |
| 新增 | `xpu/phase5/build_p5.sh`、`xpu/phase5/run_p5.sh`、`xpu/phase5/p5_results.log` |
| 新增 | `XPU_PORT_PHASE5.md`（本文件） |
| 修改（B70 only，不進 repo） | 無；`/tmp/xuan-xpu-p5/{real64,real1024,real4096,real8192,real21504}` 為執行資料，可刪 |

**授權標示**：
- `xpu/src/p5_safetensors.hpp`、`p5_weight_rotate.cpp`、`p5_dit_run.cpp`、`xpu/phase5/*.py|sh`：**原創 Apache-2.0**（xuan-xpu-port）。
  p5_weight_rotate 的 radix-4 FWHT 與 `fused_prologue_esimd.cpp` 同一數學契約（xuan `convrot_quant.hip` 語意，Apache-2.0；無複製）。
- 沿用 Phase 3/4 的檔案（`xpu_i8_gemm.cpp`、`fused_prologue_esimd.cpp`、`adaln_xpu.cpp`、`attn_omni_bridge.cpp`、`attn_dense_fast.cpp` 等）原授權不變。
- **ComfyUI**（`vendor/ComfyUI`，GPL-3.0）與 **xuan**（Apache-2.0）：本階段只**讀**其 `comfy/ldm/minimax/model.py`、`comfy/ldm/minimax/vae.py`、`comfy/text_encoders/minimax.py`、
  `comfy_extras/nodes_minimax_h3.py`、`comfy/model_sampling.py`、`xpu`/`src/models/h3/*` 等來確認 **checkpoint 格式與語意**（FinalLayer `_modulate` 的 bf16 中間舍入、adaln_out 形式、PackedLayout/positions、sigma shift 等）。
  **沒有複製 ComfyUI 程式碼**（GPL）；`make_p5_real.py` 的參考公式是原創重寫（xuan 的 fp32 reference 模式同源）。
- **omni_xpu_kernel**：phase 4b 的 `attn_omni_bridge.cpp` runtime dlopen（owner venv 的 `lgrf_sdp` sidecar，Apache-2.0）— 本階段原樣使用。
- **owner venv**（torch 2.15.0+xpu）：只用來產生參考資料（唯讀），未修改；owner 容器未停/重啟。
- 無 git commit；working tree 保留。

---

## 10. 附錄：量測 log 摘要（`xpu/phase5/p5_results.log`）

- rotate-check：weight rotation vs phase-3 torch：0.013253 % int8 不同；scale max rel err 1.1e-6；warm 0.78 ms（295.9 GB/s）
- layers-check S=64：3.2831e-02 / 4.0249e-02 / 6.8098e-02；S=1024：3.3422e-02 / 3.6045e-02 / 5.6877e-02
- isolated-check：S=64 50 層 min 4.5695e-03 mean 1.3727e-02 max 4.4544e-02；S=1024 min 4.8703e-03 mean 1.4356e-02 max 5.3151e-02
- final-check standalone S=64：video 3.3453e-03（fp32）/4.1616e-04（bf16-mod）；audio 3.4645e-03 / 4.1717e-04；final layer 2.30 ms
- forward S=64 50 層：chain relL2 1.2647（maxabs 2.1144e05, finite）；final 2.35 ms → video [24,96]/audio [32,32] finite
- forward S=1024 50 層：chain relL2 0.95224（maxabs 1.4264e05, finite）；final 3.74 ms → [504,96]/[512,32] finite
- layers-bench：S=64 55.47 ms（1.109/層）；S=1024 224.14 ms（4.483/層）；S=4096 996.99 ms（19.94/層）；S=8192 2325.05 ms（46.50/層）；S=21504 9279.93 ms（185.60/層）；oneDNN hits 796–1596 / misses 4 / entries 4
- xpu-smi 峰值：S=1024 19,778 MiB；S=4096 20,396；S=8192 21,208；S=21504 23,986 MiB；load 8.17–8.46 s（rotate 150 ms）
- 註：序列中 S=4096 layers-bench 有一次 teardown CPU segfault（dmesg 22:29:50，不影響輸出、之後 5 次重跑 exit 0）；無 GPU reset。
