# XPU 第二十六階段：Qwen3-VL TE 真 weights／gold 小 seq parity（安全 preflight）（item 98）

日期：2026-12-23（UTC）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_PHASE25.md`（sparse-attn 大 shape bench、B70 reset 23、GPU idle、owner healthy）。

**本階段結果一句話**：Qwen3-VL text encoder（MiniMax-H3 TE，50 層、hidden 5120、
int8_tensorwise **ConvRot groupsize 256**、embed BF16、無 final norm）在 B70 用真
weights 做了小 seq parity（S=7/16/30 tokens）：gold（owner venv ComfyUI，fp32
stream）與我們的 `xpu-qwen3vl-encoder`（修好後）**全部 finite、無 xe Engine reset
（23→23）、無 Oops、0 zombie、VRAM peak 24.93 GiB < 28 GiB**；**relL2 7.85e-6
(S7) / 3.70e-6 (S16) / 1.34e-6 (S30)**、corr ≈ 1.0，遠優於 ≤2e-3 目標。代價：
Phase 25 prototype 在真 weights 上是**不能跑的 skeleton**（probe parser 讀不了檔、
stage() 是 TODO、qk_rmsnorm_mrope 是 no-op、16384 stack cap 讓 intermediate=25600
整層 silent return、用錯的 Sylvester Hadamard、且 activation 量化語意與 gold 不同）
→ 本階段做了 18 項修正（patch `p26_qwen3vl_encoder_gold_faithful.patch`）。最重要的
語意發現：**ComfyUI 的 int8_tensorwise 是 weight-only 量化**（`quantize_input:
False`；gold 做的是 `linear(x, dequant(W))` in fp32），不是 prototype/xuan 的
「int8 activation 動態量化」——後者與 gold 的 q_proj 輸出差 relL2 2.6e-3。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **來源/快照** | `xpu/phase25/snapshot/` → B70 `/tmp/xuan-xpu-p26/snapshot`（375 files, 4.5 MB）；不動 bot-2；不 commit。工作副本 `xpu/phase26/work/xpu-qwen3vl-encoder/`；`xpu/phase26/snapshot/` = phase 25 snapshot + phase 26 patch（與 work byte-exact）；patch `xpu/phase26/patches/p26_qwen3vl_encoder_gold_faithful.patch`（`git apply -p1` OK）。B70 `/tmp/xuan-xpu-p26` 結束**已清掉**。 |
| **真 weights（probe，無 GPU）** | `…/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors`（27.14 GB；另有 `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` 15.69 GB — **不是**我們要的格式，未使用）。`__metadata__.minimax_h3_te = {"num_hidden_layers": 50, "output": "unnormalized_hidden_after_layer_50"}`。50 層、hidden 5120、q_dim 8192、kv_dim 1024（64 heads / 8 kv heads，head_dim 128）、intermediate 25600、vocab 151936、embed BF16 [151936,5120]、**無 model.norm**（final_norm=false）、無 lm_head。每層 7 個 `int8_tensorwise` convrot 矩陣：`{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}`（**256，不是 prototype 假設的 64**）；weight I8 [N,K] + weight_scale F32 [N,1]。無 comfy_quant 的 embed、無 pre_quant_scale。另有 `visual.*`（F8_E4M3 為主的 vision tower ~1.19 GB）。 |
| **ConvRot 矩陣** | comfy-kitchen `_build_hadamard` 是 **regular Hadamard**（h4=[[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]；h4⊗h4⊗…／sqrt(gs)；gs=64→1/8、256→1/16），xuan `had4_f32` 也是同一個。prototype 用的是 **Sylvester/Walsh** butterfly（且未正規化）→ 錯的旋轉 → 已修。 |
| **Gold 語意（關鍵發現）** | ComfyUI `comfy/quant_ops.py` 的 `QUANT_ALGOS["int8_tensorwise"]` 是 `quantize_input: False` → `MixedPrecisionOps.Linear` 走 `weight_only_quant` 分支：`weight.to(dtype)` **dequantize**（`(q*scale)@H` 轉回原基底）→ fp32 `F.linear`。也就是 **gold 是 `linear(x, dequant(W))` in fp32：沒有 activation 量化**。我們用 Python 驗證：gold 的 q_proj_out 與 `x @ dequant(W)^T` 的 relL2 = 3.4e-7（與「int8 rowwise 量化 activation」的 eager int8_linear 結果差 2.6e-3）。gold 的 hidden stream 是 **fp32**（CLIP patcher `set_model_compute_dtype(torch.float32)`；hook 看到 ln/q_proj/o_proj/down 輸出全是 float32；SDPA fp32、RMSNorm fp32、RoPE fp32）。 |
| **Gold 取得** | `samples/p26_te/scripts/te_gold_p26.py`：owner `.venv-xpu/bin/python` + vendor ComfyUI **唯讀**（`comfy.sd.CLIP` + `MiniMaxH3TEModel`）；`xpu:0`；`clip.tokenize(raw prompt)`（MiniMaxH3 raw prompt，無 chat template）；`encode_from_tokens_scheduled` → cond [1,S,5120] fp32 → `/tmp/xuan-xpu-p26/gold.npz`。3 個 prompt：S=7「a cat sitting on a wooden chair」（3.30 s）、S=16「A red fox runs across…」（2.71 s）、S=30「A wide shot of a quiet harbour…」（2.45 s）。 |
| **記憶體 preflight** | `plan_device_bytes(max_seq)` 修好帳務後：plan(64)=24.232 GiB、plan(256)=**24.321 GiB**（26,114,581,504 B）、plan(1024)=24.686 GiB、plan(6144)=27.115 GiB——**全部都 < 28 GiB**。實際 staged bytes（256-byte 對齊）= plan 同值。B70 總 VRAM 31.89 GiB、gold 跑前 free 29.66 GiB；host RAM 31 GiB（注意 prototype 的 SafetensorsView 目前把 27 GB 檔讀進 std::vector，所以 probe/stage 期間 host RAM 峰值 ~27 GB —— 有成功但 headroom ~2 GiB，下一步改真 mmap；stage 用 64 MiB pinned staging chunk）。**xpu-smi 觀察峰值 GPU Memory Used = 25,525 MiB = 24.93 GiB**（s16、s30 都是），< 28 GiB、餘 ~4 GiB headroom。 |
| **我們的 run（gated）** | 三組 S：S=7（encode 10.24 s）、S=16（6.56 s）、S=30（11.44 s）；stage 16.7–16.8 s（含 15s 讀 27 GB 檔）、probe 14.7–15.9 s；全部 `finite=yes`、rc=0、reset 23→23、oops 6→6、zombie 0→0、healthy 3、GPU 回 idle 0% / 228 MiB。 |
| **Parity（vs gold fp32，全 50 層，同 token ids / 同 leading 0 positions）** | S=7：**relL2 7.845e-6**、maxabs 0.1240（gold 有 outlier 15889 @ row0 col731；相對 7.8e-6）、corr 0.99999999999988。S=16：**relL2 3.703e-6**、maxabs 0.0566、corr ≈1.0。S=30：**relL2 1.337e-6**、maxabs 0.01367、corr ≈1.0。layer-0 中間值（S=7）：relL2 2.78e-6、maxabs 4.4e-5（q_proj relL2 2.5e-6）。**全部 ≤ 2e-3 目標**（優 ~250–1000×）；finite 全部 yes。bf16 輸出（`out.hidden_bf16`，RNE of fp32）relL2 1.111e-3 = bf16 舍入底（與 bf16(gold) 同）。 |
| **修正 patch** | `p26_qwen3vl_encoder_gold_faithful.patch`：18 項（見 §4）：parser dtype `++i`、未知 dtype（F8_E4M3）不拒收、parse convrot_groupsize + 逐層 comfy_quant 檢查、regular Hadamard、gold-faithful fp32 路徑（arot = x@H fp32；gemm_f32_i8w）、fp32 activation stream、實作 qk_rmsnorm_mrope_f32、拿掉 16384 stack cap、實作 stage() sub-allocator + pinned staging memcpy、plan_device_bytes 帳務、set_max_seq_len、mrope host→device copy、wait 順序 + hidden_f32 輸出、driver in-order queue、debug hooks、host-stub 相容（malloc_host 非模板、std:: math）。superbuild `xpu_qwen3vl_encoder_host`/`_sycl` 都 BUILT。 |
| **事故/停止** | **無** xe Engine reset（23→23，每次 gated 都比對）、**無 Oops**（6→6）、**無 segfault**、0 zombie、owner healthy 3、GPU idle。有一次 build 第一次 run 在 stage() 因 plan(6144) vs plan(256) 被拒（rc=7，無 GPU 工作）；一次 in-order queue 沒設造成 kernel race（輸出全零，fixed；無 reset）。沒有 OOM，沒有重試。 |
| **B70 狀態** | 開機（uptime 1 day 6:09、無 reboot）、owner healthy 3、GPU idle 0%、GPU Mem 228 MiB、0 zombie、SSH 正常、reset **23**（無新增）、oops 6（無新）、host RAM 可用 29 GiB。**沒有 poweroff/reboot**。 |
| **交付** | `XPU_PORT_PHASE26.md`（本檔）、`xpu/phase26/{work,snapshot,patches/p26_qwen3vl_encoder_gold_faithful.patch,patches/README.md}`、`samples/p26_te/{README.md,scripts/,logs/,results/}`。**無 commit**。B70 `/tmp/xuan-xpu-p26` **已清掉**。 |

---

## 1. 來源、快照、安全前置

1. **快照**：`xpu/phase25/snapshot/` → tar → B70 `/tmp/xuan-xpu-p26/snapshot`（375 files，
   4.5 MB）；工作副本 `xpu/phase26/work/xpu-qwen3vl-encoder/`（= snapshot +
   phase 26 patch）；`xpu/phase26/snapshot/`（完整）。
2. **B70 安全前置（13:40Z 起）**：uptime 1 day 4:58（無 reboot）、GPU Util 0%、GPU Mem
   228 MiB、Power 59 W、Core Temp 44 °C、zombie 0、owner healthy **3**、reset **23**、
   oops **6**；`xpu-smi discovery` 正常；host RAM 31 GiB（可用 ~28–29）。
3. **規則**：一個 GPU job 一個 process（gold 或 ours 二選一，從不同時）；單一
   in-order queue；device USM + `malloc_host` pinned staging chunk（64 MiB 重複用）；
   每個 run 由 `run_gated_p26.sh` 包住（pre/post xpu-smi、dmesg Engine reset count、
   oops、zombie、healthy-container；reset 增加 → rc 99 STOP；zombie 增加 → rc 98
   STOP；**不重試**）。任何 OOM/segfault/reset/Oops 立即停手。
4. **範圍**：只做 Qwen3-VL text encoder（TE）；沒碰 vision tower、DiT、video/audio VAE、
   audio；沒改 owner venv/vendor/`~/h3-intel`。

---

## 2. Preflight（先不開 GPU）

### 2.1 真 weights 檔／格式（host Python 讀 safetensors header）

```
/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/text_encoders/
  qwen3vl_32b_minimax_h3_int8_convrot.safetensors   27,141,342,152 B   <- 本階段使用
  qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors      15,687,142,551 B   <- 不是這個格式
  qwen_2.5_vl_7b_fp8_scaled.safetensors              9,384,670,680 B   <- 無關
```

- `__metadata__`: 只有 `minimax_h3_te = {"num_hidden_layers": 50, "output":
  "unnormalized_hidden_after_layer_50"}`。
- 1602 個 tensor；`model.*` 25.95 GB、`visual.*` 1.19 GB。
- 50 層；每層 25 個 tensor：`input_layernorm.weight` BF16 [5120]、
  `post_attention_layernorm.weight` BF16 [5120]、`self_attn.q_norm.weight` BF16 [128]、
  `self_attn.k_norm.weight` BF16 [128]、7 × (`…proj.weight` **I8** [N,K]、
  `…proj.weight_scale` **F32** [N,1]、`…proj.comfy_quant` U8 JSON)。
- 7 個矩陣：q_proj [8192,5120]、k_proj [1024,5120]、v_proj [1024,5120]、o_proj [5120,8192]、
  gate_proj [25600,5120]、up_proj [25600,5120]、down_proj [5120,25600]。
- `comfy_quant` 全部相同：`{"format": "int8_tensorwise", "convrot": true,
  "convrot_groupsize": 256}`（**256**）。
- `model.embed_tokens.weight` **BF16** [151936, 5120]（151936×5120 = 777.6M → 1.556 GB）；
  沒有 `embed_tokens.comfy_quant`。
- **沒有 `model.norm.weight`**（final_norm=false、無 lm_head）→ output 是「layer 50
  之後未正規化 hidden」。
- `visual.*`：BF16 為主（norm/merger），視覺 patch/merger 的 `weight_scale` 是
  **F8_E4M3**（prototype 的 dtype 表不認識 → parser 原本會炸，見 §4 #2）。

**結論**：格式 = INT8 tensorwise ConvRot，groupsize **256**，weights 已旋轉
（regular Hadamard）——**在 prototype 支援的格式類別內**（非 NVFP4/INT4；不用另寫
adapter），但 groupsize 與 Hadamard 種類與 prototype 假設不同 → 修（§4）。

### 2.2 記憶體估算（`plan_device_bytes`）

原 prototype 的 `plan_device_bytes` 有帳務 bug（embed 被 `*= num_hidden_layers` 乘 50 →
**plan(256) = 95.3 GiB**）。修好後（與 stage() layout 逐項對齊、256-byte 對齊、
fp32 stream 的 buffer、arot_f32）：

| max_seq | plan_device_bytes | GiB |
|---|---|---|
| 64 | 26,018,401,280 | 24.232 |
| 256 | 26,114,581,504 | **24.321** |
| 1024 | 26,505,856,000 | 24.686 |
| 6144 | 29,114,352,640 | 27.115 |

（stage 實測：256 用 26,114,581,504 B = 同 plan；< 28 GiB budget、< 31.89 GiB total；
gold 跑前 free 29.66 GiB。）Weight 佔 24.17 GiB（embed 1.556 GB + 50×(487.6 MB int8 +
0.287 MB scale + norms)）；activations（S=256）< 100 MiB；xpu-smi 觀察峰值
**25,525 MiB = 24.93 GiB**（含 gold baseline 415 MiB）。**可行，不需 blocker。**

### 2.3 Gold 路徑（owner venv、vendor 唯讀）

- owner `.venv-xpu/bin/python`（3.12.3，torch 2.15.0+xpu，comfy_kitchen 0.2.41，
  omni_xpu_kernel 0.2.0b3）；vendor ComfyUI v0.44.0（`comfy.sd.CLIP` +
  `comfy.text_encoders.minimax.MiniMaxH3TEModel`、`MiniMaxH3Tokenizer`）。
- `comfy_kitchen` 在本機 active backend = **eager**（registry：ascend/cuda unavailable，
  triton available 但 `get_capable_backend("int8_linear", …)` 回 eager）。
- **但** gold 的 Linear 不是 `ck.int8_linear`：`comfy/quant_ops.py` 的
  `QUANT_ALGOS["int8_tensorwise"]["quantize_input"]=False` → `MixedPrecisionOps.Linear.
  forward` 走 `weight_only_quant` 分支 → `weight.to(dtype)` **dequantize**（
  `dequantize_int8_convrot_weight`: `(q.float()*scale)` 再 rotate back 用 regular
  Hadamard）→ `F.linear` fp32。我們 hook `ck.int8_linear`/eager/triton 都沒被呼叫，
  traceback 顯示是 `comfy.ops.mixed_precision_ops.Linear.forward → _forward`。
- 用 Python 驗證：gold 的 q_proj 輸出 == `ln @ dequant(W)^T`（relL2 **3.4e-7**）、
  == `ln @ W_fp32^T * scale`（no-quant 3.6e-7）；與 eager int8_linear（int8 rowwise
  量化 activation）差 **2.6e-3**。
- gold 的 hidden stream：hook 顯示 ln/q_proj/o_proj/down 輸出 **float32**；RMSNorm
  fp32（F.rms_norm，weight bf16→fp32）；M-RoPE：text-only（position_ids.shape[0]=1）
  不走 `interleaved_mrope` 分支 → 全部 freq 用 axis-0（T），cos/sin [1,1,S,128] →
  split-half 旋轉（out[d]=x[d]·c−x[d+64]·s、out[d+64]=x[d]·s+x[d+64]·c，c/s = cos/sin(pos·θ^(−2d/128))）；
  SDPA fp32、causal mask（fp32 min/4）、GQA enable_gqa、scale 1/√128。
- 3 個 prompt 的 gold：S=7（3.30 s）、S=16（2.71 s）、S=30（2.45 s）；CLIP 載入 ~24 s。

---

## 3. 我們的 run（gated；一個 process、一個 device buffer、in-order queue）

### 3.1 建置（B70）

```bash
source /opt/intel/oneapi/setvars.sh         # oneAPI 2026.2.1（icpx -fsycl -O3 -std=c++20）
icpx -fsycl -O3 -std=c++20 \
     -I /tmp/xuan-xpu-p26/snapshot/xpu-superbuild/common \   # common/sycl/sycl.hpp → 真 sycl.hpp + __hip_bfloat16
     -I /tmp/xuan-xpu-p26/work/include \
     scripts/te_parity_p26.cpp work/src/qwen3vl_encoder_xpu.cpp work/src/sycl_kernels.cpp \
     -o bins/te_parity_p26
```

（1 個 compile unit；無 oneDNN 需求。`probe_dbg`/`plan_dbg` 是 CPU-only 小工具。）

**superbuild target 驗證**：把 `xpu/phase26/snapshot` 同步到 B70 `/tmp/xuan-xpu-p26-sbcheck`，
依 Phase 19/22 的 `xpu-superbuild/scripts/phase19_setup_shim.sh` + `cmake --preset b70`
（oneAPI 2026.2.1、oneDNN 2026.1）configure 後 `make xpu_qwen3vl_encoder_host
xpu_qwen3vl_encoder_sycl` → **兩個 target 都 BUILT**（`[100%] Built target
xpu_qwen3vl_encoder_host` / `..._sycl`）。過程中修了 2 個 host-stub 相容小問題（見 §4
#17–18）。

### 3.2 測試矩陣（全部經 `run_gated_p26.sh`；一個 process 一個 shape）

| # | prompt | S | shape out | gold | ours | relL2 | maxabs | corr | finite | PASS/FAIL | timing | reset |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| G1 | "a cat sitting on a wooden chair" | 7 | [7,5120] | `gold.npz` (fp32) | `out_s7.f32` | **7.845e-6** | 0.124 | 0.99999999999988 | yes | **PASS** | gold encode 3.30 s；ours encode 10.24 s（stage 16.7 s、probe 14.7 s） | 23→23 |
| G2 | "A red fox runs across a snowy meadow while a hawk glides overhead." | 16 | [16,5120] | `gold_s16.npz` | `out_s16.f32` | **3.703e-6** | 0.0566 | 0.99999999999987 | yes | **PASS** | gold 2.71 s；ours 6.56 s（409.9 ms/tok） | 23→23 |
| G3 | "A wide shot of a quiet harbour at sunrise: … gulls circle above the masts." | 30 | [30,5120] | `gold_s30.npz` | `out_s30.f32` | **1.337e-6** | 0.0137 | 0.99999999999951 | yes | **PASS** | gold 2.45 s；ours 11.44 s（381.4 ms/tok） | 23→23 |
| D1 | (G1) layer-0 debug（stop_after_layer=0） | 7 | [7,5120] | `gold_l0.npz` l0_out | `out_s7_l0.f32` | **2.784e-6** | 4.39e-5 | ~1.0 | yes | **PASS** | 6.98 s | 23→23 |
| R1 | (G1) rerun 最終 patch（std:: math 相容修正後） | 7 | [7,5120] | `gold.npz` | `out_s7.f32`（rerun） | **8.333e-6** | 0.1318 | 0.99999999999987 | yes | **PASS** | 10.30 s（stage 16.7 s、probe 20.7 s） | 23→23 |

（R1 與 G1 同一份 weights/gold；relL2 7.845e-6 → 8.333e-6 的微小差來自 `std::` math
換 `sycl::` math 的 fp32 連續實作順序差，兩者都 ≪ 2e-3。）

- maxabs 全部由 gold 的 outlier 主導（gold 有 3 個 >1000 的元素，max 15889 @ row0 col731；
  列 731 的 mean abs 2421）——相對誤差 7.8e-6；其他的 per-row relL2 5e-6–3.2e-5。
- `out.hidden_bf16`（RNE of fp32）與 bf16(gold) 一致，relL2 1.111e-3（bf16 舍入底）。
- 「relL2 ≤ 2e-3 目標」達成（優 250–1000×）。
- 之前 debug 的失敗/修正（同樣 gated；不列為結果）：第一次 stage() rc=7（plan(6144)
  對不上 plan(256)，修 set_max_seq_len）；in-order queue 沒設 → 第一次 GPU run 輸出
  部分為零（kernel race；當場無 reset；修 driver 後 layer-0 立即 6.3e-3、再用
  gold-faithful path → 2.78e-6）。

### 3.3 VRAM / 資源（xpu-smi 1 s 取樣）

| run | 起始 GPU Mem | peak GPU Mem | peak util | 結束 GPU Mem | 結論 |
|---|---|---|---|---|---|
| gold xpu（S7/16/30） | 228–415 MiB | （gold 進程的 torch 已含 ~24 GiB 權重；進程結束回落） | 100% | 415 MiB | — |
| ours S=16 | 415 MiB | **25,525 MiB = 24.93 GiB** | 100% | 228 MiB | < 28 GiB |
| ours S=30 | 415 MiB | **25,525 MiB = 24.93 GiB** | 100% | 228 MiB | < 28 GiB |

（`logs/vrammon_s16.txt`、`vrammon_s30.txt`；peak 24.93 GiB = 24.32 GiB plan +
415 MiB baseline + 驅動 overhead。）**沒 OOM、沒 OOM kill、沒 host RAM 壓力**。
注意：prototype 的 `SafetensorsView::open()` 是把 27 GB 檔讀進 `std::vector`
（所以 probe/stage 花 ~15 s、host RAM 峰值 ~27 GB；B70 31 GiB 可用 29、headroom
~2 GiB）；本階段沒改這塊（下一步改真 mmap/pread）。

### 3.4 本階段 GPU run 清單（全部 gated，log 在 `samples/p26_te/logs/`）

- `p26_gold_xpu`（gold S=7）、`p26_gold_xpu_s16`、`p26_gold_xpu_s30`
- `p26_te_s7`（第一次，rc=7 stage too small — 只有 probe/plan，無 kernel）
- `p26_te_s7_l0`（第一次 stop-layer=0 驗證；wait 順序問題 → rms 0.037 vs gold l0 0.376）
- `p26_te_s7_l0dbg`（wait 順序修好、in-order queue 設好、舊 int8 activation path → l0 relL2 6.3e-3）
- `p26_te_s7_l0dbg2`（gold-faithful fp32 path → l0 relL2 **2.78e-6**）
- `p26_te_s7_full`（gold-faithful path 全 50 層；S=7 PASS）
- `p26_te_s16`、`p26_te_s30`（PASS）
- `p26_te_s7_rerun`（最終 patch，std:: math 相容修正後；relL2 8.333e-6）
- 每個都有 `_pre` / `_output` / `_post`；每次 post 都 `dmesg Engine reset count:
  before=23 after=23`、`oops 6→6`、zombie 0→0、healthy 3。

---

## 4. 修正 patch（`p26_qwen3vl_encoder_gold_faithful.patch`，18 項，詳見 `xpu/phase26/patches/README.md`）

摘要（1=最嚴重）：

1. **safetensors parser dtype bug**：`pstr()` 停在 closing quote，`dtype` 欄位沒 `++i`
   → 下一個欄位從 `,"shape"` 誤讀 → probe 直接 fail（err 空字串）。修 `++i`。
2. **未知 dtype**（`visual.*` 的 `F8_E4M3` 等）：`kDtBytes[0]=4` 高估 → `bad offsets`
   → probe fail。修：未知 dtype 的 nbytes 由 file offsets 取（`off1−off0`）。
3. **convrot_groupsize 硬寫 64、不 parse JSON、不檢查其他 layer**：修 parse
   `convrot_groupsize`（真值 **256**）、只接受 64/256、逐層驗證 7 個 comfy_quant 同
   格式同 gs 且 q_proj.weight 是 I8 [q_dim,hidden]、weight_scale 存在。
4. **錯的 Hadamard**：Sylvester/Walsh（未正規化）→ **regular Hadamard**
   （h4⊗h4…/sqrt(gs)；4-point butterfly strides 1,4,16[,64]），與 comfy-kitchen
   `_build_hadamard`/xuan `had4_f32` 一致；純 Python 驗 `x@H` 相符。
5. **gemm 重複旋轉 activation**（又硬寫 gs=64）→ 新版 gemm 不再旋轉。
6. **gold 語意不同**：新 gold-faithful fp32 路徑（`launch_rmsnorm_f32_convrot_f32`、
   `launch_convrot_rotate_f32`、`launch_swiglu_convrot_f32`、`launch_gemm_f32_i8w`）：
   activation 旋轉（fp32, x@H）→ 與 int8 旋轉權重做 fp32 dot × w_scale = 代數上
   `linear(x, dequant(W))`。舊的 int8-activation 路徑函式保留但不用。
7. **fp32 activation stream**（gold 是 fp32）：q/k/v/attn_out/proj_out/mlp_gate/mlp_up
   全 `float*`；新 `arot_f32`。
8. **`launch_qk_rmsnorm_mrope_bf16` 是 no-op** → 實作 `launch_qk_rmsnorm_mrope_f32`
   （per-head RMSNorm fp32；split-half RoPE）。
9. **16384 stack cap**（K=25600 直接 return → intermediate 全 silent 不處理）→
   以 group 為單位（`float gq[256]`）pass 1 absmax / pass 2 quantize；無 cap。
10. **stage() skeleton → 實作**：caller 單一 device buffer 內 256-byte 對齊切出
    embed、每層 4 norms + 7×(int8 qweight + f32 w_scale)、fp32 activations、arot、
    rope、token/pos、workspace；每個 tensor 經 64 MiB `malloc_host` pinned chunk 一次
    `q.memcpy`（`q.wait()`；權重各複製一次），最後 `sycl::free(stage_buf)`。
11. **plan_device_bytes 帳務 bug**（embed 被 ×50 → plan(256)=95.3 GiB）→ 重寫與
    stage() layout 對齊：plan(256)=**24.321 GiB**、plan(6144)=27.115 GiB。
12. **cfg_.max_seq_len 沒被設定**（預設 6144）→ 加 `set_max_seq_len(n)`（driver 呼叫）。
13. **host pointer mrope_pos_3xs 傳給 kernel** → 先 `q.memcpy(rb_.pos_ids_3xs, …)`
    device；nullptr → 0..S-1（text-only = gold arange 路徑）。
14. **host memcpy 沒有 wait/順序錯** → 先 kernel→`q.wait()`→host memcpy；加
    `out.hidden_f32`（gold 同格式 fp32）輸出。
15. **driver 用 out-of-order queue（預設）** → 模組要求 in-order；改
    `sycl::queue{default_selector_v, property::queue::in_order()}`（模組 API 註解本來
    就寫「queue must be in-order」）。
16. **debug hooks**：`stop_after_layer`、`TE_DBG_DUMP` layer-0 中間值 dump。
17. **host-stub 相容**：`sycl::malloc_host<uint8_t>(n, q)` 模板形式在 superbuild 的
    `common/sycl/sycl.hpp` stub 不存在 → 改 `static_cast<uint8_t*>(sycl::malloc_host(n, q))`。
18. **`sycl::fmax/fabs/sqrt/exp/rint/pow/cos/sin` → `std::…`**（`<cmath>`）：stub 沒有
    sycl:: math；真的 oneAPI SYCL 用 std:: math 也 OK。host (`xpu_qwen3vl_encoder_host`)
    與 sycl target 都 BUILT。

**Patch 驗證**：`git apply -p1` 於 phase25 snapshot 根 OK；套後與 work copy byte-exact
（`diff -r` 無差異）。`xpu/phase26/snapshot/` = phase25 snapshot + patch。

---

## 5. 差異來源分析

- 修好後 relL2 1.3e-6–7.8e-6：主要來自 fp32 累加順序（我們的 gemm 是 K 序 scalar
  累加，gold 是 torch fp32 GEMM）與 exp/cos/sin 實作差異；不是系統性偏差（corr ≈1.0，
  每 row 誤差均勻 ~5e-6）。
- **設計層面的差異**：若沿用 prototype/xuan 的「int8 rowwise 量化 activation + 旋轉
  後 int8 dot」路徑，q_proj 輸出會與 gold 差 **relL2 2.6e-3**（我們的 Python emulation
  對 gold q_proj_out 量到 2.606e-3；與我們 kernel 的 int8 path 同）——這是 gold 的
  `quantize_input: False`（weight-only int8）與 xuan 的 int8-activation 設計不同。
  因目標是 vs gold，本階段改用 gold-faithful fp32 路徑；若日後要 xuan 風格 int8
  activation 快路徑，需要另外驗它的精度（不再是 gold 的 relL2 ≤2e-3，而是相對
  dequant-fp32 的 ~2.6e-3/proj，累積後可能超過）。
- **RoPE**：text-only（position_ids 單軸）→ gold 走非 interleaved 分支（全部 freq 用
  axis 0）；我們的 kernel 在 nullptr/單軸 3×S 同值時行 axis-0 → 相同。若未來有
  vision tokens（3 軸不同）需 gold 的 interleaved mrope；我們的 kernel 已有
  interleaved 路徑（未在本階段測）。
- **maxabs 0.124**：全是 gold outlier（15889 @ row0 col731）的 7.8e-6 相對誤差；
  per-row relL2 max 3.2e-5（S=30）。

---

## 6. 限制 / 未覆蓋 / 風險

1. **正確性優先的 scalar SYCL**（每個輸出元素一個 work-item、K-dot scalar）：S=7/16/30
   的 encode 6.6–11.4 s（380–1460 ms/token）——**不能用來跑長文**。50 層 × 7 個
   gemm 的 weights 讀取是 memory-bound：每個 (m,n) 元素讀一整條 W row（K bytes），
   M=7 → W 被讀 7 遍（每層 ~34 GB、50 層 ~1.7 TB）。下一步：XMX/oneDNN int8/bf16
   GEMM（把 weights 排成 K-major tile；xpu-xmx-kernels 的 `gemm_convrot_int8_bf16_out`
   或 oneDNN matmul）與 vectorization。
2. **XMX fast path 不在本階段**：encode() 現在沒有 `XPU_USE_XMX_KERNELS` 分支（原
   prototype 的 xmx.* 呼叫已拿掉；`-DXPU_USE_XMX_KERNELS` build 的程式碼不再呼叫）。
   DESIGN §8 的 XMX 整合待 Phase 27。
3. **safetensors 讀取**：`SafetensorsView::open()` 目前把整個 27 GB 檔案讀入
   `std::vector`（host RAM peak ~27 GB；B70 可用 29 GB，headroom ~2 GB）。下一步改真
   mmap（pread/mmap + offsets）以免 host RAM 壓力。
4. **`plan_device_bytes` 的 workspace 按 max_seq**：plan(6144)=27.1 GiB；> 6144 會超
   28 GiB budget。長文/大 shape 需要 streaming weights 或 chunked activations。
5. **沒做 `model.norm`**（checkpoint 沒有）、沒做 lm_head（`lm_head=False`）、沒做
   vision tower/deepstack、沒做 `minimax_token_tags`（只對 text-only；output 是
   unnormalized hidden after layer 50，與 metadata 一致）。
6. **gold 是 weight-only int8 dequant → fp32**：這是 owner ComfyUI 在本機的實際行為
   （v0.44.0、comfy_kitchen 0.2.41、eager backend）；若 owner 換成 XPU-native
   backend 或 `quantize_input=True` 的版本，gold 會變（屆時 relL2 需重看）。
7. **`stop_after_layer`、`TE_DBG_DUMP` 是 debug 用**；`TE_DBG_DUMP` 只在 layer 0 dump。
8. **owner venv/vendor/模型檔 唯讀** 未改；新套件無（全部用 owner venv + 系統 oneAPI）。
9. 沒測 S>30；沒測多 batch / 多 prompt batching。
10. 沒有 commit。

---

## 7. 事故 / 停止條件

- 無 xe Engine reset（每次 run pre/post 比對 23→23）、無 Oops（6→6）、無 segfault、
  無 OOM、無 zombie（0→0）、owner healthy 3、GPU 回 idle（0%、228 MiB）。
- B70 從頭到尾**沒有** poweroff/reboot（uptime 1 day 5:57）。
- 兩次可修正的失敗（非 STOP 條件）：(a) 第一次 stage() rc=7「device buffer too
  small」（cfg_.max_seq_len=6144 vs plan(256)）→ 加 `set_max_seq_len`；(b) in-order
  queue 沒設致 race（不能在結果表採信）→ driver 加 `property::queue::in_order()`。
  都沒 OOM、沒 crash、沒 reset。

---

## 8. 下一步（Phase 27 建議）

1. **效能**：把 gold-faithful path 的 scalar gemm/attention 換成 XMX/oneDNN
   （int8 dot 或 bf16 XMX，weights 是 int8+scale 可 dequant 或直接用 int8 dpbusd）；
   S=256/1024 真 weights 小 seq timing；目標 ms/token 級。
2. **真 mmap**：safetensors pread/mmap（減 host RAM peak 27 GB → 幾乎 0）；weights
   stream 或 tile 的 VRAM 策略。
3. **長 seq**：S=64/128/256 plus plan(6144)=27.1 GiB；長 seq 需 chunked activations
   （目前 activations 是 O(S·I)）。
4. **TE 整合進 standalone pipeline**：把 xpu-qwen3vl-encoder（text-only）接進
   xpu-pipeline 的 conditioning；vision tower / M-RoPE 3 軸 / token tags 下一階段。
5. **回歸**：保留 gold npz、parity script 當回歸；每次 kernel 改動都重跑 S=7/16/30。
6. **選項**：比較 gold-faithful（dequant fp32）vs xuan int8-activation 快路徑的精度
   （目前後者與 gold 差 2.6e-3/proj）；若要 xuan 風格的 int8 快路徑，需重新定
   acceptance（可能是 vs xuan ref 而 not vs ComfyUI gold）。

---

## 9. 交付清單

| 路徑 | 內容 |
|---|---|
| `XPU_PORT_PHASE26.md` | 本報告 |
| `xpu/phase26/patches/p26_qwen3vl_encoder_gold_faithful.patch` | 修正 patch（4 檔：header、driver、kernels hpp/cpp） |
| `xpu/phase26/patches/README.md` | patch 逐項說明 |
| `xpu/phase26/work/xpu-qwen3vl-encoder/` | 修好的模組（可 build） |
| `xpu/phase26/snapshot/` | phase25 snapshot + patch（375 files） |
| `samples/p26_te/README.md` | 重現說明、檔案清單 |
| `samples/p26_te/scripts/{te_gold_p26.py,te_parity_p26.cpp,run_gated_p26.sh,mon_vram.sh,plan_dbg.cpp,probe_dbg.cpp}` | gold / ours driver / gate / monitor / preflight tools |
| `samples/p26_te/logs/` | 所有 gated run 的 pre/output/post + vrammon |
| `samples/p26_te/results/{gold.npz,gold_s16.npz,gold_s30.npz,gold_l0.npz,out_s7.f32,out_s16.f32,out_s30.f32,out_s7_l0.f32,out_s7.bf16,gold_tokens_s*.bin,gold_pos_s*.bin,parity_summary.json}` | gold 與我們的輸出 + parity 數據 |
| B70 `/tmp/xuan-xpu-p26` | **已清除**（work、bins、dbg、gold、logs 都已拉回 repo；不保留） |

## 10. 收尾（B70 狀態，2026-12-23 22:49 UTC+2 量測 / 14:49Z）

- uptime 1 day 6:09（無 reboot；**保持開機**）、GPU Util 0%、GPU Mem 415 MiB、reset
  **23**（無新增）、oops **6**（無新增）、zombie **0**、owner healthy **3**、host RAM
  可用 ~29 GiB、SSH 正常。
- `/tmp/xuan-xpu-p26` 已 `rm -rf`（另外本階段的中間 build 目錄 `/tmp/xuan-xpu-p26-sbcheck`
  也已刪）；`/tmp/xuan-xpu-p23`、`p21`、`p22` 等舊目錄仍在（未動）。
- **無 commit**（工作樹只新增 `xpu/phase26/`、`samples/p26_te/`、`XPU_PORT_PHASE26.md`）。
