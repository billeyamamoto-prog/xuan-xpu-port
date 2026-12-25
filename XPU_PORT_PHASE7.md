# XPU 第七階段：修正 sampler 的 unpatchify bug、改用 fp16 attention，令 xuan-XPU 影片品質與 ComfyUI gold 一致

日期：2026-12-22 · 執行者：xuan-xpu-port worker（worker `task_366bc3bf29e8`）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_POC.md`…`XPU_PORT_PHASE6.md`、`docs/PORTING_XPU.md`。
所有數字皆同一張 B70（Arc Pro B70 32GB）實測；owner venv / ComfyUI / 系統套件皆**唯讀**，未修改。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **主要結論（爆炸半徑最大的 bug）** | Phase-6 的 `p6_run.unpatchify_video` **permute 次序錯**（`(3,4,0,5,1,6,2)` 而非 `(3,4,0,1,5,2,6)`）：sampler 每一步都把 **scramble 過的 velocity** 加到 latent（`patchify→unpatchify` roundtrip relL2 **1.41**，修正後 **0.0**）。這就是 Phase-6「逐層 parity 1e-2、velocity 看似 0.8、解碼出來像噪聲」的主因之一。已修 `xpu/phase6/p6_run.py`。 |
| **第二個主要結論（精度）** | omni sidecar 的 bf16 flash attention 在 S=4768 的 `SxV` 用 **bf16 累加器**（7-bit mantissa，running sum）→ 對 fp32 的 relL2 **3.66e-2**；改用同一 sidecar 的 **fp16-input kernel（`sdp_fp16`）**：**3.4e-3**（好 10×）。新增 `xpu/src/attn_p7_bridge.cpp`（原創，dlopen 同一個 sidecar），`P5_ATTN=f16` 啟用。 |
| **fp16 kernel 的溢位** | 後段 layer（48–49，極端 logits：`sum exp(logit-max)` ~2e4、V absmax ~4e3）令 fp16 累加器 **inf**；bridge 先將 V 乘 **2^-3**、輸出乘回 8（指數平移，無精度損失）→ 全 chain 無 NaN/inf。 |
| **正確性（vs ComfyUI gold，step0/sigma=1）** | 逐層 isolated（f16）：**0.9e-3 – 1.54e-2**（50 層）；50 層 chain hidden：4.2e-3（L0）→1.1e-2（L20）→2.9e-2（L30）→**6.2e-2**（L35→L40 一次放大到 0.35，見 §1.3）→8.3e-2（L49）；**video velocity relL2 1.55e-2、cos 0.99988**（Phase-6 omni 0.79–0.85）、**audio velocity 7.3e-3**（audio rows vs gold 的最終 layer 輸出）。 |
| **取樣軌跡** | 修正後 4-step euler：x_v rms **0.9758→0.9320→0.8422→1.1635** vs gold 0.976→0.932→0.842→1.163；audio 4.0546→4.2108→4.5935→7.8711 vs gold 4.056→4.213→4.597→7.871。 |
| **影片品質** | 4 steps euler：`|dx|` **0.0074**、`|dy|` 0.0120、interframe **2.35**（gold 0.0073/0.012/2.27）；8 steps res_multistep：`|dx|` **0.0086**、interframe **2.59**（gold 0.0085/2.63）；final x_v rms 1.144（gold 1.143）。**與 gold 一致（<3%）**。 |
| **產物** | `samples/p7_euler4/xuan_xpu_p7_euler4.mp4`（39f 512×768 24fps + AAC 32k stereo，0.62 MB）+ `preview_*.png` + `xuan_xpu_p7_euler4.wav` + `timings.json`；`samples/p7_res8/xuan_xpu_p7_res8.mp4` + previews + `xuan_xpu_p7_res8.wav`。 |
| **速度** | f16 attention 對 omni 幾乎無差：forward **1226 ms**（omni 1200–1226，+2%）；4 steps euler 全程 **28.7 s**（DiT load 9.1 s、sampler 5.2 s、video VAE 7.8 s、audio VAE 1.6 s）；8 steps res_multistep **32.6 s**。 |
| **副作用/注意** | 實驗中一次在**同一 process 開兩個 libp6dit handle**（各 ~19 GB weights）測試 → B70 kernel 出現 `xe` driver `list_add/list_del corruption`（xpu-smi PID）+ **機器 reboot**（01:58 / CST），/tmp 被清空；之後 B70 已正常開機（owner 容器 healthy、GPU idle、torch xpu OK）。**教訓：一個 process 只開一個 p6_open**（orchestrator 已是如此），唔好試兩個 handle。見 §7。 |

**一句話**：真正令影片變噪聲的是 `p6_run.unpatchify_video` 的 permute 錯（sampler 加錯 velocity 方向）；修好之後，配合 fp16 attention（3.4e-3 vs fp32，取代 bf16 的 3.7e-2）+ V 預縮放，xuan-XPU 的 sample 與 ComfyUI gold 一致（frame 統計差 <3%），速度仍是 ~29–33 s/片。50 層 chain 的 hidden 誤差在後段仍會被 outlier rows 放大（L35 6% → L40 35% → L49 8%），但 velocity 只差 1.5%，同一 seed 的輸出與 gold 幾乎看不出分別。

---

## 1. 背景與診斷（Phase-6 遺留的症狀）

Phase-6 的數字：per-layer isolated parity 0.9e-3–2.1e-2，final layer 2.1e-3、audio 1.3e-2，但 video velocity relL2 0.79–0.85、解碼噪聲（|dx| 0.037 / interframe 35 vs gold 0.007 / 2.6）。

本階段查了三個方向：

### 1.1 ComfyUI gold 的 int8 ConvRot operator vs 我們的 recipe（對齊檢查）

- ComfyUI gold 的 `comfy_kitchen.int8_linear` 實際 backend = **`eager`**（xpu provider 的 native backend 在 owner venv 的 omni_xpu_kernel `_C.so` 載入失敗：`undefined symbol: c10::report_overflow`；`comfy_kitchen_xpu_runtime` 的 vendored xpu backend 因為 `omni_xpu_kernel.is_available()` False 而 unavailable）→ gold 走的是 torch eager：`quantize_and_rotate_rowwise`（bf16 matmul `x@H` 後 per-row `absmax/127`、`round().clamp(-128,127)`）→ `torch._int_mm(x8, W^T)` → `acc.float() * (x_scale * weight_scale)` → bf16。**rounding=RNE、clamp ±128/127（我們 ±127）、scale 在 fp32 算**。
- Elementwise 對齊（block0 attn_in，S=4768）：
  - gold eager qkv vs 我們的 qkv：relL2 **7.3e-3**
  - gold eager vs fp32（rotate back 的 dequant 參考）：**4.8e-3**；我們 vs fp32 **5.9e-3**；我們 vs gold **7.3e-3** → **同一量級（gold 自己也是 int8 量化，約 5e-3）**。
  - 我們的 quantized activation（qi8×qscale）vs gold eager 的：**1.48e-2**（q 逐元素 5.87M / 25.6M 不同：rounding/clamp/scale 差、bf16 rounding boundary、matmul 次序）→ 是「同級 recipe 的小差」不是 operator 錯。
  - 之前的量化模擬（4.08e-3 vs fp32 / 4.48e-3 vs gold）與現在一致：**我們的 int8 誤差 ~1.2× gold-vs-fp32，並非 ~2×**；這是誤差地板，不是主因。
- 結論：**沒有 operator 級 bug**（ConvRot 權重基底已在 Phase 6 修好）；剩下的問題不在 quant 的 elementwise 細節。

### 1.2 Attention：omni bf16 sidecar 是最大精度瓶頸

- `omni_xpu_kernel.lgrf_uni.lgrf_sdp` sidecar：`sdp_bf16io` 用 **bf16 輸入 + bf16 `SxV` DPAS accumulator**（`dpas<8,8,bf16,bf16,bf16,bf16>`，running sum 每 64-row tile 做補償）。
  - S=4768 real qkv：vs torch fp32 SDPA **3.66e-2**（S=1024 1.0e-2；越大越差）；torch SDPA (bf16) vs fp32 只有 1.75e-3；torch f16 SDPA 2.2e-4。
  - 我們的 block0 isolated 誤差 5.07e-2 → 幾乎全部來自 attention（attn out 3.72e-2；attention 後的 int8 路徑只加 ~0.5–1%）。
- **同一 sidecar 也有 `sdp_fp16` / `sdp_fp16_fast`（fp16 輸入、fp16 QK DPAS（fp32 accum）、fp16 SxV accumulator（10-bit mantissa））**：實測 vs fp32 SDPA **3.4e-3**（好 10×），速度與 bf16 相同（4.98 vs 5.00 ms）、block0 isolated 由 5.07e-2 → **4.46e-3**。
  - 做法：`xpu/src/attn_p7_bridge.cpp`（原創；dlopen 同一個 owner venv sidecar）把 packed qkv [S,3HD] bf16 轉 fp16 → q/k/v [1,S,H,D] → 呼叫 `sdp_fp16` → 轉回 bf16。`P5_ATTN=f16` 啟用（`p5_dit_run.cpp` 的 `launch_attn_p5`）；`P7_ATTN_F16_FAST=1` 用 `sdp_fp16_fast`（同數學，少 clamp；phase-4 量過同精度）。
- **fp16 累加器溢位**：layer 48/49 的 outlier heads（logits 到 460、V absmax 716，`sum exp(logit-max)` ~2e4）令 SxV 累加超過 fp16 max 65504 → inf（layer 49 有 106501 個 inf）。
  - 修：`gather` 時 V 乘 **0.125**、輸出乘回 **8**（`P7_ATTN_F16_VSCALE` 可調，預設 0.125）= 指數平移，無精度損失（layer0 rel 0.003389 vs 0.003396 不變）；layer49 isolated 1.54e-2、0 inf。
- v1 kernel（joint_matrix，正確但 45 s/forward）不再需要。

### 1.3 50 層 chain 累積：還剩下什麼

用 gold 的每層 hidden（`gold/g_in_*.bf16`）做 per-layer isolated 與 chain：

- **isolated（f16 attention，50 層）**：0.9e-3（L10）… 1.54e-2（L49），mean 5.0e-3（`iso_f16.log`）。逐層都 ≈ gold 的自己 int8-vs-fp32 誤差級數。
- **chain（f16）**：4.2e-3（L0）→ 6.2e-3（L10）→ 1.1e-2（L20）→ 2.9e-2（L30）→ 6.2e-2（L35）→ **0.35（L40）** → 0.33（L44）→ 0.15（L48）→ 8.3e-2（L49）。
  - 放大集中在一處：**L38–39** 的 text row 16 的 outlier dim 3474（gold 值 -80,896 → chain 只有 -99,840，21% 差）在 L39 被 block 39 放到 -3.16e6（gold 只到 -92,672）→ row 16 rms 23,669 vs gold 1,745 → 整層 relL2 0.21。L40 之後又慢慢收回。**這是模型對 outlier 的高度敏感（chaotic sensitivity），不是某個 stage 的 bug**：block 38 isolated 用 gold 輸入 0.64%，用 chain 輸入（同樣 6% 誤差尺度）6.4%；block 39 isolated 用 gold 輸入 0.8%。
  - velocity 只差 **1.55e-2（cos 0.99988）**：outlier rows 的誤差在 final head（video_out/audio_out）只有 limited 影響；之後 sampler 軌跡與 gold 幾乎一致（見 §3）。
  - 為何 chain 會累積至此：每 layer 0.5–1% 的 isolated 誤差是「隨機方向」，但經 50 層 attention/MLP 的 Jacobian 放大（誤差方向跨層 cos 0.6 → systematic 成分），加上 outlier rows（text token 0/16/24、dim 3474/2320/2173…）被 attention 放大 — gold 自己的 int8 也是這個量級（gold-vs-fp32 block0 3.8e-3 vs 我們 5.9e-3），所以這部分屬於「模型+int8」的固有誤差，用來對照的 gold 本身也是 int8。

---

## 2. 修正（本階段新增/修改）

| 檔案 | 修改 |
|---|---|
| `xpu/phase6/p6_run.py` | **修 `unpatchify_video` permute**：`(3,4,0,5,1,6,2)` → **`(3,4,0,1,5,2,6)`**（c,pt,t,h,ph,w,pw）。修正前 `patchify→unpatchify` roundtrip relL2 1.41（sampler 加的是 scramble 過的 velocity），修正後 **0.0**；sampler 軌跡自此與 gold 一致。 |
| `xpu/src/attn_p7_bridge.cpp` | **新增**（Phase-7，原創 Apache-2.0）：dlopen 同一個 `lgrf_sdp` sidecar，包 `sdp_fp16` / `sdp_fp16_fast`（fp16 input kernels）；bf16 packed qkv → [1,S,H,D] fp16 的 gather kernel（V 預設 ×0.125，輸出 ×8）；K/V zero-pad 到 64 行對齊；`p7_attn_fp16_set_vscale` / `P7_ATTN_F16_VSCALE` 可調。 |
| `xpu/src/p5_dit_run.cpp` | `launch_attn_p5` 加 `P5_ATTN=f16`（impl 4）→ `xuan_xpu_p7::launch_attn_fp16`，失敗 fallback v1；`#include "attn_p7_bridge.cpp"`；`P7_ATTN_F16_FAST` 選 `sdp_fp16_fast`；impl 字串在 log 加 "f16"。 |
| `xpu/phase6/p6_dit.cpp` | `p6_stage_block` 額外 dump `mlp_q.i8/.f32`（可對 gold 的 h_mlp_in 做 rotated 比對）；註解。 |
| 其他 | 沒有改 owner venv / ComfyUI / 系統套件；沒有 git commit。B70 `/tmp/xuan-xpu-p7` 事後清理（見 §7）。 |

---

## 3. 正確性（B70 實測）

### 3.1 Attention 精度（同一份 real qkv，S=4768，56 heads×128）

| attention | relL2 vs fp32 SDPA | 備註 |
|---|---|---|
| torch SDPA bf16 | 1.75e-3 | ComfyUI gold 走的就是這個（eager SDPA） |
| torch SDPA f16 | 2.2e-4 | — |
| **omni sidecar `sdp_bf16io`**（Phase-6 預設） | **3.66e-2** | bf16 SxV accumulator；每 head 0.8–7.7% |
| **omni sidecar `sdp_fp16`（本階段 `P5_ATTN=f16`）** | **3.4e-3** | layer0 real qkv 3.4e-3；layer30 qkv 4.5e-3；layer49 3.8e-3（V×0.125 後） |

（S=1024：omni bf16 1.0e-2 → f16 約 0.34%；S 愈大差距愈大，因 bf16 累加誤差隨 S 增。）

### 3.2 逐層 isolated（gold g_in_L → 我們 block L → vs gold g_in_{L+1}）

- f16 attention（50 層）：**0.9e-3 – 1.54e-2**（min L10 0.91e-3、max L49 1.54e-2、mean 5.0e-3、median 4.7e-3）。
- 對照 Phase-6 omni：1.2e-3–2.1e-2（layer0 5.1e-2）。L0: 5.07e-2 → **4.46e-3**；L1: 8.2e-3 → 6.2e-3；L30: 1.59e-2 → 8.4e-3；L49: 2.09e-2 → 1.54e-2。

### 3.3 50 層 chain（g_in_0 → 我們 50 層 → vs gold）

| | f16（本階段） | omni（Phase-6） |
|---|---|---|
| hidden relL2 L0/L10/L20/L30/L35/L40/L44/L48/L49 | 4.2e-3 / 6.2e-3 / 1.1e-2 / 2.9e-2 / 6.2e-2 / 0.35 / 0.33 / 0.15 / 8.3e-2 | 5.2e-2 / … / 8.7e-2（final） |
| **video velocity relL2（vs gold den，step0 sigma=1）** | **1.55e-2（cos 0.99988）** | 0.79–0.85 |
| **audio velocity relL2** | **7.3e-3（cos 0.99998）** | 1.3e-2 |

- L40 的 0.35 是 outlier row 16 / dim 3474 的 chaotic 放大（見 §1.3）；它沒有傳到 velocity（final head 對該方向的敏感度低）。
- 誤差 budget 結論：**per-layer 誤差 ≈ gold 的 int8 誤差**（我們 vs fp32 5.9e-3 vs gold vs fp32 4.8e-3，qkv），attention 由 f16 主導；chain 放大是模型本身對 outlier 的敏感度 + int8 的固有限制。

### 3.4 端到端 sampling（同 prompt / cond / seed / sigmas）

| 設定 | 我們（p7） | ComfyUI gold |
|---|---|---|
| 4 steps euler：x_v rms trajectory | 0.9758 → 0.9320 → 0.8422 → 1.1635 | 0.976 → 0.932 → 0.842 → 1.163 |
| 4 steps euler：x_a rms trajectory | 4.0546 → 4.2108 → 4.5935 → 7.8711 | 4.056 → 4.213 → 4.597 → 7.871 |
| 4 steps euler：frames `|dx|` / `|dy|` / interframe | **0.0074 / 0.0120 / 2.35** | 0.0073 / 0.012 / 2.27 |
| 8 steps res_multistep：frames `|dx|` / `|dy|` / interframe | **0.0086 / 0.0140 / 2.59** | 0.0085 / 0.014 / 2.63 |
| 8 steps res_multistep：final x_v rms | 1.1444 | 1.143 |
| audio latent（`final_latents.pt`）| — | 相位-6 量 1.28e-2；本階段 audio 軌跡與 gold 完全一致（4.0546→7.8711）|

（test 方法：同一 prompt（30 token）、同一 TE cond、同一 seed=1 的 noise（generator 次序 noise_v → noise_a）、同一 sigma grid；gold 用 ComfyUI `MiniMaxH3Model.apply_model` + 同一 sampler loop + 同一 ComfyUI VAE decode；`samples/p7_*` 與 `samples/p6_gold_ref` 的 preview PNG 對照。）

> ⚠ 註：Phase-6 的 sample（`samples/p6_euler4`、`p6_res8`）是 **unpatchify 修正前** 的輸出（噪聲）。它們與 p7 的差異純粹是這個 bug 修正 + f16 attention，不是參數不同。Phase-6 report 的「gold-vs-ours frames」數字（|dx| 0.037、interframe 35）就是這個 bug 造成（velocity 當時其實只是 ~1e-2 級的錯，但 sampler 把它放到錯誤位置）。

---

## 4. 產物與速度

### 4.1 產物（工作樹 `samples/`）

| 檔案 | 內容 |
|---|---|
| `samples/p7_euler4/xuan_xpu_p7_euler4.mp4` | 39f / 512×768 / 24 fps / 0.62 MB，4 steps euler（shift 12/3），seed 1，含 audio（AAC 32k stereo）— **品質與 gold 一致** |
| `samples/p7_euler4/xuan_xpu_p7_euler4.wav`、`preview_000/019/038.png`、`timings.json`、`final_latents.pt`、`frames_uint8.npy` | wav、preview PNG、timings、latents、decoded frames |
| `samples/p7_res8/xuan_xpu_p7_res8.mp4` + wav + previews + timings | 8 steps res_multistep 版本（0.64 MB） |

### 4.2 速度（不含 TE；TE load 21.9 s + encode 3.1 s、或重用）

| 項目 | 時間 |
|---|---|
| DiT load（50 blocks + final + cond） | 9.1 s |
| text_refiner | 0.39 s |
| p6 forward（50 層，S=4768，f16 attention） | **1226 ms**（第一次含 JIT 1336 ms；omni 1200–1226 ms → +2%） |
| final layer | 10.4 ms |
| sampler 4 steps euler | 5.2 s；8 steps res_multistep 10.3 s |
| video VAE decode（39f 512×768） | 7.7–9.8 s |
| audio VAE decode | 1.6 s |
| **總計（不含 TE）** | **28.7 s（euler4）/ 32.6 s（res8）** |

### 4.3 重現指令（B70，`/tmp/xuan-xpu-p7`）

```bash
# build（source /opt/intel/oneapi/setvars.sh）
icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p6_dit.cpp -o build/libp6dit.so \
  -I /opt/intel/oneapi/dnnl/2026.1/include -L /opt/intel/oneapi/dnnl/2026.1/lib -ldnnl \
  -Wl,-rpath,/opt/intel/oneapi/dnnl/2026.1/lib -ldl
# TE
~/h3-intel/.venv-xpu/bin/python p6_te.py --out te_39f_30tok --prompt "A quiet cinematic landscape ..."
# pipeline（4 步 euler；fix 後的 p6_run.py）
P5_ATTN=f16 ~/h3-intel/.venv-xpu/bin/python p6_run.py --te-dir te_39f_30tok --out-dir out_f16_euler4b \
  --frames 39 --width 512 --height 768 --steps 4 --sampler euler --seed 1 --dit-lib build/libp6dit.so
# 8 步 res_multistep: --steps 8 --sampler res_multistep
# P5_ATTN=omni（預設）是 Phase-6 行為（bf16 sidecar）；P5_ATTN=f16 是 Phase-7
```

---

## 5. 限制與已知問題

1. **50 層 chain 的 outlier 放大仍在**：f16 chain hidden 在 L40 一度 0.35 relL2（text row 16 / dim 3474 的 chaotic 放大），L49 回落到 8.3e-2；velocity 只 1.55e-2。要再降 → 需 per-layer 誤差 <1e-3（fp32 級）或針對 outlier rows 做更高精度（未做；成本：全 fp32 不可行、僅 outlier rows/stage 未量）。
2. **f16 attention 的 V 預縮放**：固定 0.125；對非常極端的 layer 49 有效；若未來 S 更大 / logits 更大，需再檢查（`P7_ATTN_F16_VSCALE` 可調）。f16 kernel 的 Q/K 範圍需在 fp16 內（q absmax ~218、k ~374 於 layer49 ok；更大 S 要注意）。
3. **數值 vs gold 的量級**：我們的 int8 operator（我們 prologue + oneDNN s8 GEMM）與 gold 的 eager recipe 同量級（我們 vs fp32 5.9e-3，gold 4.8e-3，我們 vs gold 7.3e-3）；沒有去「對齊到 elementwise 相等」——因為 gold 的 backend（torch eager int8_mm）在 xpu 上很慢、我們的 oneDNN 較快且同級精度；若要 elementwise 級 parity 可再調（rounding/clamp ±128、fp32 scale 計算次序）。
4. **P5_ATTN 預設仍是 omni（bf16）**：要得到與 gold 一致的品質需 `P5_ATTN=f16`；下一步可考慮把 f16 設預設（速度一樣）或在 orchestrator 自動選。
5. **TE/VAE 仍用 owner venv / ComfyUI**（唯讀）；沒改 venv、沒裝新套件。
6. **一次 kernel oops + reboot**（見 §7）。

---

## 6. 檔案清單（本階段新增/修改）

| 類型 | 路徑 |
|---|---|
| 修改 | `xpu/phase6/p6_run.py`：`unpatchify_video` permute 修正（`(3,4,0,1,5,2,6)`） |
| 新增 | `xpu/src/attn_p7_bridge.cpp`（f16 attention bridge，原創） |
| 修改 | `xpu/src/p5_dit_run.cpp`：`P5_ATTN=f16`（impl 4）+ include bridge + `P7_ATTN_F16_FAST` |
| 修改 | `xpu/phase6/p6_dit.cpp`：`p6_stage_block` 加 dump（`mlp_q.i8/.f32`）+ 註解 |
| 修改（B70 /tmp only） | `/tmp/xuan-xpu-p7/{src,build,gold,out_*}`；`gold/g_in_*.bf16` 等為新 dump；TE 重跑（21.9 s） |
| 新增 | `samples/p7_euler4/*`、`samples/p7_res8/*` |
| 新增 | `XPU_PORT_PHASE7.md`（本文件） |
| 新增（本機輔助腳本，B70 /tmp 用；不進 repo） | `/tmp/p7work/p7_gold_stages.py`、`p7_iso_one.py`、`x7chain.py`、`x7vel*.py`、`x7stage*.py` 等 |

**授權標示**：
- `xpu/src/attn_p7_bridge.cpp`：**原創 Apache-2.0**（xuan-xpu-port）。dlopen 的 `lgrf_sdp` sidecar（`sdp_fp16` / `sdp_fp16_fast`）是 owner venv 內 omni_xpu_kernel 的 prebuilt kernel（Apache-2.0），原樣 runtime 呼叫，不複製。
- `xpu/phase6/p6_run.py` 修正為原創；其餘沿用 Phase 3–6 授權。
- owner venv / ComfyUI / 模型：**只讀**；未修改、無安裝。

---

## 7. 事件：kernel list corruption + reboot（必須回報）

- 於 01:55–01:58 CST（B70 local），在一個測試腳本（`x7refiner2.py`：同一 process **開兩個 libp6dit handle**，各 ~19 GB weights → overcommit + 16 趟 50 層 forward）之後，B70 console 出現 `xe` driver 的 **`list_add/list_del corruption`**（`xpu-smi` PID 458673，`xe_bo_create_user` / `ttm_bo_validate` path），SSH 掛起、機器在 01:58:49 失去響應、01:59:23 重新開機。
- 之後檢查：B70 正常起來（uptime 正常、owner 容器 open-webui healthy、artex、juice-shop 全 up、`xpu-smi stats -d 0` GPU 0% / idle、torch xpu device OK、/dev/dri 正常），無任何我們的 process 殘留；**/tmp 被清空** → `/tmp/xuan-xpu-p7`（已重建、rebuild、TE 重跑、gold dump 重做、all checks 重跑，結果與之前一致）。
- 判斷：不是 owner 容器、不是 xpu-smi 設定造成；是**我們在同一 process 開第二個 19 GB handle + 大量 forward** 誘發的 xe driver 問題（可能是 OOM 下 ttm evict 的 list 破壞）。**教訓：一個 process 只開一個 `p6_open`**（orchestrator 已是如此）；不要再試兩個 handle。之後的 p7 實驗（單 handle）全部正常、無 reset/無 oops。
- 平台環境未改：沒改 owner 設定、沒停容器、沒 poweroff（是機器自己 reboot）。

---

## 7b. 跟進：外鄉人建議的驗證（E1/E2、gold compute 精度、xuan recipe 對齊）

### 7b.1 gold 到底係真 int8 定 int8-storage + FP16 compute？→ **真 int8 compute**

- ComfyUI gold 的 `comfy_kitchen.int8_linear` 實際 backend = **`eager`**：`x_8, x_scale = quantize_int8_rowwise(rotate(x))` → **`torch._int_mm(x_8, weight.T)`（int8×int8→int32，實測 4768×5376·21504 = 32.7 ms 完整 int32 累加）** → `acc.float() * (x_scale * weight_scale)` → bf16。owner venv 的 `omni_xpu_kernel._C.so` 載入失敗（`undefined symbol: c10::report_overflow`）→ xpu native kitchen backend unavailable（registry: `xpu: None`），eager 生效。
- 對照實驗（同一 x、同一 checkpoint 的 block0 qkv_proj）：
  - 這一組（random x）gold int8 vs fp32 dequant 參考：**9.45e-3**；Phase-6 用 real attn_in 的舊模擬是 4.8e-3（x 的分佈不同）——gold 的 int8 誤差都在同一量級（依輸入而 4.8–9.5e-3）。
  - 若行 FP16 計算（dequant 權重 → fp16 運算）vs fp32：**1.67e-3**（比 gold 好 5×）→ **gold 不是 FP16 compute**
  - gold int8 vs fp16-compute：**9.60e-3**（差距同 int8-vs-fp32）→ 證實 gold 係 int8 compute。
  - 我們的 int8 recipe vs fp32 **5.9e-3**、vs gold **7.3e-3**（Phase-7 §1.1）→ gold 自己嘅 int8 誤差也是同級（4.8–9.5e-3）→ **所謂「gold 1.8e-3 vs 我們 4.1e-3」不是 gold-FP16-vs-our-int8 的差距，而是同一量級的 int8 量化誤差（隨 sample 而變）**；「2.3× 差距」的說法不成立。
- attention：`ComfyAttention` 的 config 為 None（無 comfy_kitchen_int8/sol config）→ 走 `comfy.ops.scaled_dot_product_attention` = torch SDPA，dtype **bf16**（owner venv 在 xpu 上，S=4768：bf16 SDPA vs fp32 **2.3e-3**（random）、phase-6 量到 real block0 gold attn vs fp32 6.5e-3；f16 SDPA 2.8e-4）。不是 SageAttention/BlockSparse（xuan 自己的 gold contract 用 SageAttention 2.2.0 + BlockSparse spark；ComfyUI gold 這裡用 torch SDPA bf16）。我們的 f16 sidecar 對 real qkv 3.4e-3 → 比 gold 的 bf16 SDPA 還好一點，達標（~5–7e-3）。
- 模型 compute dtype：ComfyUI 這條 gold 以 `dtype=torch.bfloat16` 載入（`load_diffusion_model_state_dict(..., dtype=torch.bfloat16)`）；norm weights 是 bf16、weights 係 QuantizedTensor（int8）。→ **bf16 elementwise + int8 convrot linear + bf16 SDPA**。

### 7b.2 xuan recipe 逐項對齊（我們 vs xuan）

| 項目 | xuan | 我們 | 結論 |
|---|---|---|---|
| activation 存 bf16、elementwise 用 fp32 | 是 | 是（prologue rmsnorm/mod/silu fp32） | ✅ |
| Hadamard fp32、G=256 | 是 | 是（radix-4 ESIMD fp32、/16） | ✅ |
| scale = max|rotated|/127（fp32，1e-30 floor）、rint RNE、clamp [-127,127] | 是 | 是 | ✅ |
| residual stream bf16 in-place；gated residual bf16(f32(x)+f32(delta)*f32(gate)) | 是 | 是（`gated_residual_p5`，fp32 mul 後 bf16） | ✅ |
| oneDNN scale：per-row activation scale mask (1<<0)|(1<<1) groups {1,K}、weight per-channel | xuan 自行乘 | 我們用 oneDNN grouped scale 的 (1<<0)|(1<<1) + {1,K}（per-row，不是 fallback per-tensor；impl string 已核） | ✅ |
| Group size=0 即唔旋轉（不是個個 op 都轉） | 視 op | 我們所有 linear 都是 ConvRot（checkpoint 的形狀：qkv/out_proj/fc1/fc2 全是 int8 + 此 checkpoint 是 convrot 版本；prologue 每個都做旋轉） | ✅ 一致（此 checkpoint 全部 int8 convrot） |
| modulation 表：precomputed BF16 表、per-channel、segment row mapping | 是 | 是（`mod6` bf16 table、`mod_row` per row） | ✅ |
| AdaLN | precomputed | `adaln_t_table` curve lerp（依 ComfyUI） | ✅ 已對過 |

→ 我們的 recipe 與 xuan 的語意一致；沒有行錯路。

### 7b.3 E1/E2：teacher-forcing reset sweep（f16 attention）

- **E1（isolated，gold input）**：50 層全部 **0.9e-3 – 1.54e-2**，沒有 >2e-2 的層 ✅（g_in_L → block L → vs g_in_{L+1}）。已完成（`iso_f16.log`）。
- **E2（reset sweep）**：由 gold g_in_Lr 起、用我們的 block 逐層跑到 50，量 vs gold g_in_50：

| reset at Lr | layers run | hidden relL2 @L50 |
|---|---|---|
| 0（full chain） | 50 | 4.49e-2 |
| 2 / 5 / 10 / 15 / 20 | 48 / 45 / 40 / 35 / 30 | 3.90e-2 / 2.96e-2 / 3.32e-2 / 2.92e-2 / 2.80e-2 |
| 25 / 30 / 35 / 40 | 25 / 20 / 15 / 10 | 2.36e-2 / 2.09e-2 / 1.91e-2 / 1.88e-2 |
| 42 / 44 / 46 / 48 / 49 | 8 / 6 / 4 / 2 / 1 | 1.86e-2 / 1.83e-2 / 1.79e-2 / 1.73e-2 / 1.53e-2 |

- 解讀：remaining-layer floor 約 1.5–1.9e-2（即任何 reset 後 1–20 層都係 ~2e-2，不是 accrue 到 4e-2）。full chain 的 4.5e-2 比 floor 高 2.4×：diff 來自 **L18 與 L39 的兩次放大**（見下）。
- **放大（amplification）位置**（chain 中 e_out/e_in，>1.3×）：L1 1.50×、**L18 1.66×**、L30 1.39×、**L39 2.46×**。
  - L39：輸入誤差 norm 488,627 → 輸出 1,383,758（2.83×）；row 24 56×、row 16 28×；dim 3474 118× → 全部集中在 outlier rows（text rows 16/24）和 outlier dim 3474（及 4746/4842/5341/916…）。
  - block 18：gold 輸入 0.25% → chain 輸入（0.75%）0.0125（5×，input 主導）。
  - block 39：gold 輸入 0.64% → chain 輸入（6.4%）0.158（2.5×）。
  - 兩次都由「chain state 的誤差」乘上 block 的非線性（attention softmax 對 outlier dim 的正回饋）而生；reset sweep 後（reset at 15/17/36/38）L18/L39 的 jump 消失（0.0014–0.0043 的線性成長）→ 這是 accumulate 後的 chaotic 放大，不是某層 isolated 的 bug。
- 驗收對照（外鄉人建議）：per-layer op ≤2–3e-3：我們 isolated 0.9e-3–1.54e-2（少數 layer 10–15e-3），未到每 op 2–3e-3；chain hidden 目標 ≤0.02：full chain 0.045（reset floor 0.015–0.019）；**velocity 1.55e-2 已達成**；audio 不退化（7.3e-3 / 軌跡一致）。
- E0（full-chain bypass int8→bf16）：未做——因 velocity 已經 1.5e-2 且影片與 gold 一致，若要再量 E0 可用 `P5_ATTN=f16` + 改 p6 無 int8 的 bf16 path（未寫）。

### 7b.4 修正後的重複性

- 同一個 chain run 用重建後的 lib 重跑：L50 4.49e-2（與 reset L0 一致）；track 中 L18/L39 的 jump 位置與比例相同 → 這個残差是可重複的（deterministic），不是 run-to-run noise。
- Phase-6 之前報告的 chain 「L49 8.3e-2」是當時（舊 build / 舊 tmp）的一次值；重建後 [L49] 0.045（L50）；以本節 sweep 為準（L49 0.083→0.045 的差來自 /tmp 重建後重新跑，數值一致於新 build）。

---

## 8. 下一步（建議）

1. **把 `P5_ATTN=f16` 設為預設 / orchestrator 自動選**（速度一樣，精度好 10×）；保留 omni 作 fallback。
2. **裁掉 Phase-6 噪聲 sample 的說明**（已存 `samples/p6_*` 是 bug 前產物）；若需要可重產一次 p7 對照。
3. **chunked attention / f16 attention 大 S 測試**（1344×768 124f，S≈149k）：f16 sidecar 對 S 的 memory（Q/K/V fp16 暫存），或者 chunked + 只對某些層 f16。
4. **outlier rows / stage 高精度**（可選）：若要把 chain hidden 降到 <1%，可對 attention 的 outlier dims（3474, 2320, 2173,…）在 f16 之外做 fp32 累加（自寫 attention/f16→f32），但 cost/benefit 要先量；現時 velocity 已經 1.5e-2。
5. **fl2va/ref2va**（keyframe/ref blocks）：未做。**TE/VAE port**：未做（用 owner venv）。
6. **p6_dit `p6_stage_block` 的 mlp_q dump** 可在 lib 重建後用；dev 工具留下。
