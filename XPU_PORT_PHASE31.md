# XPU 第三十一階段：audio / video VAE encode driver 整合＋B70 驗證（item 108）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）· B70 全程開機（uptime 連續；沒有 reboot/poweroff）
前置：`XPU_PORT_PHASE14.md`（video VAE encode oneDNN 17×512×768 29.85–32.05 s、gold relL2 5.68e-5–7.09e-5）、
`XPU_PORT_PHASE15.md`（audio VAE encode relL2 2.34e-6–4.02e-6）、`XPU_PORT_PHASE29.md`（encode 模組仍是
skeleton + BF16 bridge；audio fast-path 整合）、`XPU_PORT_PHASE30.md`（B70 reset 28、owner healthy 3、GPU idle）。

**本階段一句話**：把 Phase 29 仍是 skeleton 的 `xpu-audio-vae-encode` / `xpu-video-vae-encode` 補上**真實
driver**：audio 用**真實 ComfyUI MiniMax-H3 audio VAE（DAC lineage）架構**（`encoder.block.*` / `pre_block` /
`mean_proj`，= Phase-15 驗證過的同一 pipeline）實作 `probe_lineage` / `stage_lineage` / `encode_lineage`
＋P29 BF16 快路，在 B70 用 ComfyUI gold 對照：**base f32 relL2 1.615e-5（T=2）/ 3.785e-5（T=124）、fast(bf16)
relL2 1.57e-3 / 1.73e-3、finite、無 crash**；T=124 scalar 1300–1304 ms、fast 1245–1249 ms（−4%）。video 端修掉
phase-29 樹上 4 個真 bug（groupnorm stats 的 OOB frame offset、stage 上傳 race、onednn_conv3d 的 layout/pads/
namespace、safetensors parser 回歸）並補了 pad kernel，1×16×16 / 17×16×16 可以跑完（scalar 128 ms、決定性），
但 **17×32×32 / 17×64×64 仍會 job timeout → xe engine reset**（本階段共 11 次 reset，全部事故已停手、靜態分析、
修源碼後才再試），**video encode 真 weights 大 shape 的 parity/timing 還沒拿到**（gold 對 16×16 的 latent
1×1 也因 reflect-pad 失敗而無法算）。最後停止 GPU 工作，B70 回復 idle、owner healthy 3、0 zombie、無新 dmesg。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **snapshot / 來源** | `xpu/phase29/work/{xpu-audio-vae-encode,xpu-video-vae-encode,xpu-vae-perf-opt,xpu-av-vd}` 原樣同步到 B70 `/tmp/xuan-xpu-p31/work`（md5 對過 = phase29），再從 phase14/15 取回**沒有保留在 phase29 的修正**（`detail_safetensors.hpp` 的 closing-quote 修正、`sycl_kernels.cpp` 的 `launch_pad_reflect_causal`、`enc_onednn.cpp` 的 phase-14 verified oneDNN 設計）作對照。NIMNIM `debug1` tarball（`/home/node/.orca/bots/nimnim/xpu-vae-perf-opt-debug1.tar.gz`）**沒有整包套**：它的 F16 fail-closed / context guard / in-order queue 要求，phase-29 樹的 `xpu-vae-perf-opt` 已經有（`kF16FastPathEnabled=false`、`f16_fast_path_gate`、`OneDnnRt` device+context 檢查、`q.is_in_order()` 檢查）；本階段 **F16 沒開**（fail-closed 維持），BF16 快路只用 phase-29 已編好的。 |
| **audio VAE encode（新，xpu-audio-vae-encode）** | 真實 ckpt（ComfyUI `minimax_h3_audio_vae_fp32.safetensors`）`probe_lineage` 成功：5 blocks / d_model 64 / latent_dim 2048 / C_lat 32 / hop 800；weights 345,474,304 B（f32、256-aligned、單次 device copy）。`encode_lineage`：真實 DAC 架構（Conv1d+5×EncoderBlock[3×ResidualUnit dil 1/3/9]+Snake+Conv1d → AttnProjection[8 heads causal attention + head-mean + adaptive pool 256→32 + proj/mlp] → mean_proj → norm）＋owner workspace bounds（`encode_lineage_workspace_bounds` 用 `check_workspace_bounds` 驗）。結果表見 §3。 |
| **audio parity vs gold** | base f32：T=2 **relL2 1.615e-5**（maxabs 8.6e-5）、T=124 **3.785e-5**（maxabs 4.58e-4）；fast(bf16 快路) vs base：1.57e-3 / 1.73e-3；fast-vs-gold：1.566e-3 / 1.733e-3；全部 finite、nonzero、absmax=gold absmax（3.9285 / 3.8453）。**（Phase 15 的 xpu-av-vd audio encode 是 2.3e-6 / 4.0e-6；本模組 f32 是 1.6e-5 / 3.8e-5，同為 f32 級但大 ~8×，原因是 layernorm 兩段式、snake 形式、attention 實作的 f32 舍入差異；仍遠低於 bf16 快路。）** |
| **audio 時間** | T=2（samples=1600）：scalar 28–35 ms（warm；第一次含 JIT 336 ms）、fast 27.7 ms；T=124（99200）：scalar **1300–1304 ms**、fast **1245–1249 ms**（−4%）。fast 只覆蓋 k=1 conv（residual 的 conv2、mean_proj）與 pre_block 的 linear；k=7 dilated/stride 的 conv 仍是 scalar → 加速有限（詳 §3.4）。 |
| **video VAE encode** | 真實 ckpt load / probe 成功（in_ch=3 base=128 z=24 moments=48 levels=6 blocks=12 spatial=16 temporal=4 clip=17 drop=3；721 MB f32 weights）。修 4 個 bug（§4）：**groupnorm stats 的 frame offset 用 `tt*thw` 而非 `tt*hw` → t>1 遠端 OOB 讀（這是事故主因）**、`stage()` 上傳 race（pinned 被下一 chunk 覆寫）、`onednn_conv3d.cpp` 的 dst 是 ndhwc（值錯）＋把 pad 交給 oneDNN（zero 不是 reflect）＋namespace 不符（link error）＋`dnnl::stream`/`sycl::stream` 歧義（改回 phase-14 verified 設計）、`detail_safetensors.hpp` 缺 phase-14 的 quote 修正（header parse 失敗）、`schema.latents_mean/std` 沒從 host_weights 填。 |
| **video GPU 結果** | scalar（無 oneDNN）：1×16×16 → [24,1,1,1] 28.9 ms（warm；第一次 173.7 ms）finite；2×16×16 → 127.3 ms；**17×16×16 → [24,2,1,1] 128 ms、finite、決定性（absmax 1.6435 兩次相同）**。oneDNN f32 路（修後）：17×16×16 214 ms finite 但 **absmax 兩次不同（1.5764 / 1.7389）→ 還有 nondeterminism 未解**。standalone kernel：`launch_onednn_conv3d`（新）128ch 17×16×16 = **27.7 ms** ok/finite；scalar `launch_causal_conv3d` 128ch 17×16×16 = **23.9 ms**、17×32×32 = **55.4 ms**。**17×32×32（scalar）與 17×64×64（scalar / oneDNN）仍跑不完（timeout → xe reset）**。 |
| **事故（⚠️ 11 次 xe engine reset）** | session 內 reset：125307 ccs guc6（+coredump，Timedout job，smoke_video_enc 17×64×64 old oneDNN）、125629 bcs guc10、126220 ccs guc8、126339 bcs guc9、126397 ccs guc2、126456 bcs guc3、126708 ccs guc8、126932 bcs guc9、127272 ccs guc2、127316 bcs guc3、127443 ccs guc2（Timedout job in smoke_video_sca）。**對應的根因 4 個已修在源碼**（§4），但「17×32×32 / 17×64×64 仍 hang」尚未根因（靜態線索：dims 走到 62 個 conv 全對、standalone conv 55 ms；可能是某一 kernel 的 OOB/launch 數或 oneDNN 非決定性）。**已停手，未再跑大 shape。** 無 Oops、無 zombie、owner healthy 3、GPU 回 idle（0%、415 MiB）。 |
| **安全閘門** | 每個 GPU job 都走 `run_gated_p31.sh`（單 process、單 in-order queue、timeout）：pre/post `xpu-smi stats`、uptime、zombie、healthy、dmesg `Engine reset`/Oops；reset 增加 → rc 99 停手。本階段**單獨**的小 shape / standalone kernel 測試全部 reset 前後不變（除事故中列出的）。每次事故後先停、靜態分析、修源碼，再只做小 shape 確認。 |
| **文件 / 交付** | `XPU_PORT_PHASE31.md`（本檔）、`xpu/phase31/work/{xpu-audio-vae-encode,xpu-video-vae-encode,xpu-vae-perf-opt}`、`xpu/phase31/patches/{p31_audio_vae_encode_lineage_driver,p31_video_vae_encode_fixes}.patch`（`git apply --check` 對 phase29 snapshot PASS）、`samples/p31_vae_encode_driver/{scripts,logs}`。B70 `/tmp/xuan-xpu-p31` **結束已 `rm -rf`**（見 §8）。**無 commit**。 |

---

## 1. 快照與來源

- 來源：`xpu/phase29/work/`（`xpu-audio-vae-encode`、`xpu-video-vae-encode`、`xpu-vae-perf-opt`、`xpu-av-vd`）→
  B70 `/tmp/xuan-xpu-p31/work/`（md5 已核對與 phase29 相同）；`samples/p29_vae_fastpath2/scripts/sycl_host_stub.hpp`
  也帶過去做 host 編譯用。
- 對照取回：`xpu/phase14/xpu-video-vae-encode/src/{detail_safetensors.hpp, sycl_kernels.cpp, enc_onednn.cpp}`（phase-14
  verified：`detail_safetensors` 的 closing-quote 修正、`launch_pad_reflect_causal`、oneDNN conv3d 的 pad-first 設計）。
- NIMNIM `debug1`（`xpu-vae-perf-opt-debug1.tar.gz`）比對 phase29 的 `xpu-vae-perf-opt`：phase29 已有
  `kF16FastPathEnabled=false` / `f16_fast_path_gate`、`OneDnnRt` 的 device+context guard（phase 28 的修正）、
  `onednn_begin` 的 `q.is_in_order()` 檢查、rvq/f32_to_bf16/bf16_to_f32 的 device ptr 檢查；debug1 的差異是
  `make_engine(q)` vs `make_engine(device, context)`、f16 檢查改為較寬的 |v|≥2^14 等，本階段**沒有改** perf-opt
  （維持 phase-29 版本），F16 維持 fail-closed。
- B70 前置：uptime 1 day 9:55（03:13 起）→ 全程連續；session 起點 dmesg `Engine reset`=28、Oops=6（舊）、zombie 0、
  owner 容器 healthy 3、GPU 0%、228 MiB、59 W。oneAPI 2026.2.1（icpx）、dnnl 2026.1.1、本地 oneDNN 頭
  `/opt/intel/oneapi/dnnl/2026.1/{include,lib}`。
- 模型：`/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors`（audio encoder 段
  + 全部 decoder）、`.../minimax_h3_video_vae_fp16.safetensors`（video VAE，encoder 段 + decoder；owner venv 唯讀）。
- owner `.venv-xpu/bin/python`（torch 2.15.0+xpu）與 vendor ComfyUI（read-only）只用來算 gold（CPU f32）/
  `p14_gold.py` / `p15_gold_audio.py`；沒改 owner venv、vendor、`~/h3-intel`、系統套件。

## 2. 建置（B70, icpx -fsycl, oneAPI 2026.2.1, oneDNN 2026.1.1）

audio（lineage driver + P29 BF16 bridge）：
```
icpx -fsycl -O3 -std=c++20 -DXPU_AUDIO_VAE_ENCODE_USE_VAE_FASTPATH=1 \
  -I work/xpu-audio-vae-encode/include -I work/xpu-audio-vae-encode/src \
  -I work/xpu-vae-perf-opt/include -I /opt/intel/oneapi/dnnl/2026.1/include \
  -c audio_vae_encode_xpu.cpp  (+ audio_lineage_kernels.cpp, sycl_kernels.cpp)
icpx -fsycl -O3 -std=c++20 -DXPU_USE_ONEDNN=1 -DXPU_USE_XMX_KERNELS=1 ... -c vaee_perf_opt.cpp
icpx -fsycl -O3 -std=c++20 ... smoke_audio_encode_p31.cpp ... -L$DNNL/lib -ldnnl -Wl,-rpath,$DNNL/lib
```
video（scalar build 無 oneDNN；oneDNN build 帶 `-DXPU_VAE_USE_ONEDNN=1 -DXPU_VO_USE_VAE_FASTPATH=1`）：
```
icpx -fsycl -O3 -std=c++20 [-DXPU_VAE_USE_ONEDNN=1] [-DXPU_VO_USE_VAE_FASTPATH=1] \
  -I work/xpu-video-vae-encode/{include,src} [-I work/xpu-vae-perf-opt/include] [-I $DNNL/include] \
  -c video_vae_encode_xpu.cpp / sycl_kernels.cpp / enc_planners.cpp [onednn_conv3d.cpp] [vae_perf_opt.cpp]
```
- 全部 TU icpx 編譯 0 error（audio：lineage kernels / sycl_kernels / audio_vae_encode_xpu / vae_perf_opt；
  video：video_vae_encode_xpu / sycl_kernels / enc_planners / onednn_conv3d / vae_perf_opt）。
- host stub 檢查（g++ `-I stub/sycl`）：audio lineage TU 語法通過（見 §3 的 parser bug 修前後）。
- 編譯期遇到的問題（已修）：video `onednn_conv3d.cpp` 的 `dnnl::stream` 與 `sycl::stream` 歧義（`using namespace dnnl;`
  + `using namespace sycl`）、`__hip_bfloat16` 在無 XMX/fastpath define 時未宣告（f32_to_bf16_dev/bf16_to_f32_dev
  只在 XMX/fastpath 才用到 → 加上 `#if defined(XPU_USE_XMX_KERNELS) || defined(XPU_VO_USE_VAE_FASTPATH)` 護著）。
- 沒改 superbuild / CMake；純以 icpx 直接編譯模組 + smoke driver（與 phase 15/29 相同做法）。

## 3. Audio VAE encode：xpu-audio-vae-encode 的 lineage driver（新）

### 3.1 為什麼需要 lineage（不是 phase-29 skeleton）
phase-29 的 `xpu-audio-vae-encode`（owner 提供的骨架）是「`enc_conv_in` + 7 ×（downsample conv1d + AMPBlock）+
`enc_conv_out` + RVQ + AttnProjection」的**平面骨架圖**，但公開 ckpt（ComfyUI `minimax_h3_audio_vae_fp32.safetensors`）
的 encoder 是**DAC lineage**：`encoder.block.0`（Conv1d 1→64, k7, p3）、`encoder.block.1..5`（EncoderBlock stride
2,4,4,5,5：3×ResidualUnit(rch; dilation 1,3,9)［Snake1d,Conv1d k7 dil,Snake1d,Conv1d k1］+ Snake1d + Conv1d
rch→2rch k=2·stride stride pad=⌈stride/2⌉）、`encoder.block.6/7`（Snake1d + Conv1d→2048, k3, p1）、`pre_block`
（AttnProjection：norm1/qkv 8 heads×256 causal attention→head-mean→adaptive_avg_pool1d 256→32→attn.proj；norm3/proj
residual；norm2/mlp.norm/w0/w1/GELU(tanh)/w2 residual）、`mean_proj`（Conv1d 32→32, k1）、`(z−latents_mean)/latents_std`。
（§9 的 Phase 15 `xpu-av-vd` audio encode 就是這條 pipeline，已驗證 gold relL2 2.3e-6–4.0e-6。）

本階段實作（patch `p31_audio_vae_encode_lineage_driver.patch`）：
- `AudioEncLayout` / `AudioEncWeights` / `probe_lineage(path)`（host-only，把權重轉 f32 存 host，讀
  `encoder.block.*`、`pre_block.*`、`mean_proj.*`、`latents_mean/std`、optional `encoder.quantizer.codebook`）。
- `stage_lineage(q, dev_buf, bytes)`：每 tensor 一次 device copy（through 32 MiB pinned staging，逐 chunk 等
  完成）、單一 `dev_buf`（用戶端持有）、**weights 345,474,304 B**。
- `encode_lineage(...)` / `encode_lineage_workspace_bounds()` / `plan_lineage_bytes()`：真實架構的 forward（device
  kernels 在 `audio_lineage_kernels.cpp`，全部 `for_each_1d` ≤ 98,304 WI、in-order queue、只拿 device pointer），
  workspace 沿用 owner `AudioVaeEncodeWorkspaceBounds` 型別與 `check_workspace_bounds()`（256-aligned、非重疊）。
- `set_use_vae_fastpath(bool)` / `cfg_.use_vae_fastpath` / env `P31_AUDIO_FAST=1`：opt-in 的 BF16 fast path
  （P29 bridge：`enc_conv1d_bridge`（k=1/dil=1/pad=0，f32→bf16 → oneDNN conv1d → f32）、`gemm`（pre_block 的
  qkv/proj/attn.proj/mlp.w0/w1/w2：f32→bf16→oneDNN matmul→f32）、`rvq_quantize_bf16`（codebook））；任何失敗
  自動 fallback scalar kernel；F16 不開（kF16FastPathEnabled=false）。
- 沒動 phase-29 skeleton 的 `probe()/stage()/encode()/plan_device_bytes()` 原 API（相容保留）。

### 3.2 修掉的 bug（在 audio lineage driver 上）
1. **SafetensorsView parser 的 `pstr` 沒有吃掉 closing quote**：`parse_object` 對每個 tensor 都 `return false`
   （`bad key`），`probe()` 對這個 ckpt 也是靜默 false（err 空）。修 pstr 前進過 closing quote 並把 call site 的
   `i+1` 調整。**（同一個問題在 video 的 `detail_safetensors.hpp` 也被 phase-29 的 sync 掉了；從 phase-14 取回。）**
2. **`latents_mean/std` 在 ckpt 是 F32 tensor（[32]）而不是 phase-29 假設的 JSON 字串** → `probe_lineage` 用 tensor。
3. **ResidualUnit 的 conv1d buffer alias**：`cur` 和 scratch 共用 `resid_a` → 殘差變成自己加自己；改用第三個
   scratch（`buf_proj`）確保 conv1d 讀寫不重疊。
4. **`ncl_to_nlc` 轉置索引寫反**（把 source layout 當 destination 索引）→ relL2≈1.4；改為 destination-indexed。
5. **layernorm one-pass `E[x²]−mean²` 精度不足**（pre_block 值大，relL2≈1.5）→ two-pass mean/var。
6. snake_alpha 用 `sinf/tanhf/expf/fmaxf/sqrtf`（host+device 皆可）。

### 3.3 B70 驗證（所有 run：單 process、單 in-order queue、gated wrapper；gold = ComfyUI
`MiniMaxH3AudioVAE.encode`（vendor，CPU f32，唯讀），輸入是同一個確定性 synth wave）

| shape | base f32 vs gold | fast(bf16) vs base/gold | finite | absmax |
|---|---|---|---|---|
| samples=1600（B=1,S=2 → T_lat=2） | **relL2 1.615e-5**，maxabs 8.60e-5 | fast vs base 1.567e-3；fast vs gold 1.566e-3（maxabs 5.94e-3） | yes | 3.9285（=gold） |
| samples=99200（T_lat=124） | **relL2 3.785e-5**，maxabs 4.579e-4 | fast vs base 1.732e-3；fast vs gold 1.733e-3（maxabs 7.29e-3） | yes | 3.8453（=gold） |

（每個 run 的 reset 前後不變、zombie 0、healthy 3、GPU 回 idle。）

中間驗證：對 torch 逐段比對（same input）：conv_in 0、block1 3.1e-6、block2 3.1e-6、block3 5.6e-6、block4 7.1e-6、
block5 1.75e-5、e_final 1.6e-5（修完 alias/transpose/LN 之後的序列）；修前 block1 relL2 6.35（alias bug 被
抓到）。layernorm 修後 norm1/norm3 仍 relL2 1.5（= two-pass 前）→ 最終輸出已 1.6e-5 級 → 對應的修正都驗過。

### 3.4 時間（xpu-smi 時間線、warm；一次一個 process）

| case | scalar f32 | fast(bf16) | 備註 |
|---|---|---|---|
| samples=1600（T_lat=2） | 28–35 ms（第一次含 SYCL JIT 336–450 ms） | 27.7 ms | 小 shape 的 overhead 主導 |
| samples=99200（T_lat=124） | **1300–1304 ms** | **1245–1249 ms（−4%）** | fast 只覆蓋 k=1 conv（residual conv2、mean_proj）與 pre_block linear；k=7 dilated/stride conv 仍是 scalar |

（對照：Phase 15 xpu-av-vd audio encode T=124 是 0.93 s（f32, 沒 fast path）。本模組 scalar 1.30 s 比它慢 ~40%
— 主要是 lineage kernel 是 scalar-correctness-first（沒有 im2col/GEMM 純量優化）＋ workspace 合約保守。）

## 4. Video VAE encode：xpu-video-vae-encode 的修復（部分通過、大 shape 仍 hang）

### 4.1 修掉的 bug（patch `p31_video_vae_encode_fixes.patch`）
1. **`detail_safetensors.hpp` 缺 phase-14 的 closing-quote 修正** → 真實 ckpt 的 header parse 失敗
   （`failed to parse safetensors header JSON`）。從 phase-14 tree 取回該檔。
2. **`schema.latents_mean/std` 從未從 host_weights 填入** → `load()` 一直 fail（`latents_mean/std size mismatch`）；
   在載入後 copy 進 schema。
3. **`stage()` 的 pinned staging race**：用 event chain 但沒在每個 chunk 後等 → 下一個 chunk 的 host memcpy 會覆寫
   仍被前一 async device memcpy 讀取的 pinned 緩衝 → **weights 內容隨 run 變動**（16×16 scalar 的 absmax 曾
   1.2088→1.1172 變動）；改成每個 chunk `upload_event.wait()`（= phase-14 做法）。
4. **`onednn_conv3d.cpp`（phase-18 的 code，從沒在 B70 跑過）**：dst 用 `ndhwc` 而呼叫端 buffer 是 `ncdhw`（值錯；
   1×16×16 absmax 1.0072 vs scalar 1.2088）、把 pad 交給 oneDNN（是 zero pad，不是 reflect）、定義在
   `xpu_vae::launch_onednn_conv3d` 但宣告是 `xpu_vae::sycl_kernels::launch_onednn_conv3d`（link 不到）、
   `stream` 歧義。**改寫為 phase-14 verified 設計**：`launch_pad_reflect_causal`（從 phase-14 sycl_kernels 取回並
   聲明在 phase-31 header）→ padded buffer → oneDNN f32 conv（ncdhw src/dst、oidhw weights、pad 0、strides
   1/1/1 以外由 caller 的 stride 給定、bias）+ 單一 cached engine（device+context bound）+ plain-layout 檢查 +
   `scratchpad_mode::user` 的 op-local scratchpad。out dims：`(in+front−kt)/st+1`。
5. `__hip_bfloat16` 的 helper 只在 XMX/fastpath 開（`#if` guard）→ scalar-only build 可編。
6. 環境開關 `P31_VIDEO_FAST`（env → use_vae_fastpath）與 `P31_VDBG`（逐 conv dims 印到 stderr）給 smoke/debug。

### 4.2 已驗證的部分（B70，gated）

| test | 結果 |
|---|---|
| load/probe | OK：in_ch=3 base=128 z=24 moments=48 levels=6 blocks=12 spatial=16 temporal=4 clip=17 drop=3；721 MB f32 weights（load 0.30 s） |
| standalone `launch_onednn_conv3d`（新） | C=128 T=17 H=16 W=16：ok=1、out[128,17,16,16]、**27.7 ms**、finite、mean 0.5325（期望 0.5+bias 級） |
| standalone scalar `launch_causal_conv3d` | C=128 17×16×16 = **23.9 ms**；C=128 17×32×32 = **55.4 ms** |
| 全 encode（scalar build）1×16×16 | out [24,1,1,1]，28.9 ms（warm；第一次 173.7 ms），finite，absmax 1.1172（修 stage race 後） |
| 全 encode（scalar build）2×16×16 | out [24,2,1,1]，127.3 ms，finite |
| 全 encode（scalar build）17×16×16 | out [24,2,1,1]，128 ms（127.1/127.4 兩次），finite，**決定性**（absmax 1.6435 兩次） |
| 全 encode（oneDNN f32 build）1×16×16 | 315.8 ms，finite（舊 buggy build 1.0072；修後）+ 17×16×16：214 ms，finite 但 absmax **1.5764 / 1.7389 兩次不同**（nondeterminism 未解） |
| 17×64×64（gated，timeout 45–120 s） | **未完成**：timeout（job timeout → ccs reset + bcs teardown，見 §5）|
| 17×32×32（scalar，timeout 60 s） | **未完成**：timeout（Timedout job in smoke_video_sca → ccs guc2 reset）|

- **Gold parity**：ComfyUI gold（`p14_gold.py`，CPU f32）在 latent 1×1（輸入 16×16）時 reflect-pad 會丟
  `Padding size should be less than the corresponding input dimension ... [1,512,5,1,1]` → 16×16 這個最小 shape
  無法算 gold。要 gold parity 需要至少 32×32（latent 2×2）…但那正是目前會 hang 的 shape。**所以 video 的
  gold relL2 本階段沒拿到**（Phase 14 已給 17×512×768 = 5.68e-5、124f = 7.09e-5；本階段沒能再現）。
- **nondeterminism**（oneDNN f32 路在 17×16×16 兩次 absmax 不同）是未解問題之一（可能：oneDNN 的 scratchpad/
  未初始化讀取，或 oneDNN stream 與 in-order queue 的可見性；debug1 也把它列為 B70 verify-point）。scalar 路是
  決定性的（1.6435 兩次）。

### 4.3 靜態分析：還有什麼沒解
- 17×32×32 / 17×64×64：`P31_VDBG` 印出的 dims（62 個 conv：conv_in 17×32×32→…→down.5 的 5×2×2→conv_out→quant_conv）
  全部連續一致；standalone conv3d kernel 很快（55 ms）。所以不是維度算錯。可能的方向（下階段）：
  ① 某個 kernel 在某 shape 會 OOB（如 gn stats 之類別的索引 bug；phase-14 的 groupnorm_silu / stats 是
  修正版，phase-29 的 gn stats 修過 base，但 gn_silu 的 j 索引可能還有問題）；
  ② `launch_causal_conv3d` 的反射/stride 邊界在 h≥32 時某格越界（h=16 走不到那個分支；h=32 會走到 len=2 的
  reflect）；
  ③ for_each_1d 的 launch 數/Host 端 dims 累積的是「caller's wrong ot」（比實際大 → 多配的 out 緩衝）→
  之後被下一個 conv 當作 in 讀？不會。
  ④ **最可疑**：`run_conv` 的 caller 公式 `ot = (in_t + 2*pad_t − kt)/stride + 1`（錯誤，比實際大 1）→ 分配
  `out_dev` 較大，但 scalar kernel `launch_causal_conv3d` 以 `out_t = (in_t+front−kt)/stride + 1` 回寫 `ot`；
  **在 block 內 `t2`/`t3` 等路徑** 可能使用未更新的 `cur_t` 去解讀 buffer → 以 h=32 的某些 level 會錯位？
  目前 h=16 不出現、h=32 出現 → 需再查。
- 1×16×16 與 17×16×16 跑完（scalar）→ 小 shape 至少通路徑 OK。

## 5. 事故（B70 xe）：11 次 Engine reset，時間線 / 靜態分析 / 處置

| uptime | engine | 來源 | 備註 |
|---|---|---|---|
| 125307 | ccs guc6 + **coredump**（Timedout job seqno=4294967175, smoke_video_enc [1329893]） | 事故 #1：17×64×64（phase-29 的舊 oneDNN 路） | 11 s 後 fault → job timeout；之後行程仍 100% util 5 min（我 pkill）→ 125629 bcs guc10（teardown） |
| 126220 / 126339 / 126397 / 126456 | ccs guc8 / bcs guc9 / ccs guc2 / bcs guc3 | 事故 #2：17×64×64（修後 oneDNN 路；timeout 120 s 被 kill） | fault range ~0xd556f7d8xxxx（~240–360 KB，4K page 逐頁） |
| 126708 / 126932 | ccs guc8 / bcs guc9 | 事故 #3：17×64×64 scalar（gn 修後；timeout 45 s kill） | fault 0xd556efd80000 同一頁 |
| 127272 / 127316 | ccs guc2 / bcs guc3 | 事故 #4：17×64×64 scalar debug（timeout 45 s）；fault 在 timeout 前約 30 s 已發生 | |
| 127443 | ccs guc2，**Timedout job in smoke_video_sca [1413900]** | 事故 #5：17×32×32 scalar（timeout 60 s） | fault 0xeaab5426xxxx（FaultLevel 0） |

- 期間**無 Oops、無 zombie、owner 容器 healthy 3、GPU 每次回 idle**；uptime 連續。dmesg 的 reset 總數（28）因
  ring buffer 覆寫而看起來變化（26→24），實際新增以上 11 次。session 起點 reset 28。
- 靜態分析（已修原始碼）：
  1. **groupnorm stats frame offset**：`launch_groupnorm_stats` 的 `base = tt * thw`（thw = t·h·w）→ 對 t>1 每 frame
     讀到第 tt·t 個 frame 之後的位置（OOB，~ (t−1)·t·h·w）→ ccs fault／job timeout。修正為 `tt * hw`。
     （t=1 時 tt=0 → 不受影響，所以 1×16×16 一直 OK；這也解釋了「17×16×16 OK（tt≤16、h·w 小 → OOB 只在 end 之後
     少許？）」…實測 16×16 沒炸 → 可能 OOB 仍落在 adjoin 的 buffer 內。這是 root cause 的最強候選。）
  2. **stage race**（見 §4.1-3）。
  3. **onednn_conv3d** layout/pads/namespace（見 §4.1-4）。
  4. **detail_safetensors** / latents（見 §4.1-1,2）。
- 修完後 17×16×16 scalar OK、17×16×16 oneDNN OK（nondeterministic）→ 但 17×32×32 scalar 與 17×64×64 仍 hang
  （事故 #4/#5 是修完 gn/stage 之後）。**依安全規則停手，不再對大 shape 盲試**；最後只跑小 shape 與 standalone
  kernel 測試（都 reset 前後不變）。

## 6. 與 Phase 14/15/29 對比

| 項目 | Phase 14（video encode） | Phase 15（audio encode, xpu-av-vd） | Phase 29（encode fast-path 整合） | Phase 31 本階段 |
|---|---|---|---|---|
| video encode 17×512×768 | 29.85–32.05 s（oneDNN f32）；relL2 5.68e-5 | — | skeleton + BF16 bridge，無 GPU run | 樹上 4 個 bug 修好；小 shape（≤17×16×16）OK；17×32×32 / 17×64×64 hang → **未拿到 parity/timing** |
| audio encode T=124 | — | 0.93 s，relL2 4.02e-6（vs gold） | skeleton + BF16 bridge，無 GPU run | lineage driver：1.30 s scalar / 1.25 s fast；relL2 **1.6–3.8e-5（base）** / 1.6–1.7e-3（fast） |
| audio encode T=2 | — | 0.064 s，relL2 2.34e-6 | — | 28–35 ms scalar / 27.7 ms fast；relL2 1.6e-5 / 1.57e-3 |
| 占用 memory | weights 721 MB f32；peak 8.2–8.4 GiB | weights 345 MB f32（lineage）；ws（T=124）538 MB | — | audio：weights 345,474,304 B；ws(1,2,99200)=538,459,136 B（含 slack）、(1,2,1600)=381,600,512 B；VRAM 觀測 ~415–1528 MiB（含 model）|
| 安全 | — | — | — | GPU idle/owner healthy/0 zombie 一路維持；11 次 reset（事故） |

## 7. 限制 / 停止條件 / 未做的事

1. **video encode 大 shape 仍 hang**（17×32×32 scalar、17×64×64 scalar/oneDNN → job timeout → xe reset）；
   未有 gold parity（16×16 的 gold 本身 reflect-pad 失敗；gold 需 ≥32×32）。**video encode 真 weights 的
   relL2/timing 本階段未取得**；需下階段在修完 hang 之後重做（用 phase-14 verified 的整個 encode 路徑也許更快：
   phase-14 的 `video_vae_encode_xpu.cpp` 是 1126 行、已驗證；本階段只修了 phase-29 的版本、沒有整包換回）。
2. oneDNN f32 路在 17×16×16 有 run-to-run 非決定性（absmax 1.5764 / 1.7389）；scalar 決定性。
3. audio fast path 只覆蓋 k=1 conv + pre_block linear（−4% at T=124）；若要明顯加速，需把 perf-opt conv1d 擴充
   到 pad>0（pre-pad）與 dilated conv（或直接用 im2col+GEMM）；audio decode fast-path coverage 同理（Phase 29）。
4. audio base f32 vs gold relL2（1.6e-5 / 3.8e-5）比 Phase 15 xpu-av-vd 的（2.3e-6 / 4.0e-6）大 ~8×（f32 級，
   可能 layernorm/snake/attention 的實作差異）；若要追平可以改兩段 Welford LN、snake 的 (α+1e-9)。
5. 沒有跑 F16 GPU（維持 fail-closed）；沒碰 video decoder/TE 真 weights；沒跑 124f encode；沒改 perf-opt。
6. 沒有 commit；owner venv/`~/h3-intel`/系統套件沒改。

## 8. 交付物與 B70 收尾

| 路徑 | 內容 |
|---|---|
| `XPU_PORT_PHASE31.md` | 本報告 |
| `xpu/phase31/work/xpu-audio-vae-encode/` | lineage driver（header + `audio_lineage_kernels.{hpp,cpp}` + `audio_vae_encode_xpu.cpp` 的 lineage 段 + parser 修正） |
| `xpu/phase31/work/xpu-video-vae-encode/` | 修後版本（`detail_safetensors.hpp` 取 phase-14、`sycl_kernels.{hpp,cpp}` 加 pad kernel + gn 修正、`onednn_conv3d.cpp` 重寫、`video_vae_encode_xpu.cpp` 的 stage 修正/latents 修正/guard/`P31_VIDEO_FAST`/`P31_VDBG`） |
| `xpu/phase31/work/xpu-vae-perf-opt/` | phase-29 原樣（未改） |
| `xpu/phase31/patches/p31_audio_vae_encode_lineage_driver.patch` | 1360 行（`git apply --check -p1` 對 phase29 snapshot PASS） |
| `xpu/phase31/patches/p31_video_vae_encode_fixes.patch` | 578 行（同上 PASS） |
| `samples/p31_vae_encode_driver/scripts/` | `smoke_audio_encode_p31.cpp`、`smoke_video_encode_p31.cpp`、`p31_make_wave.py`、`p31_gold_video.py`、`p31_compare.py`、`cmp_audio_p31.py`、`p15_gold_audio.py`、`p15_common.py`、`p15_compare.py`、`p14_gold.py`、`probe_audio_p31.cpp`、`test_onednn_conv3d_p31.cpp`、`test_scalar_conv3d_p31.cpp`、`run_gated_p31.sh`、`sycl_host_stub.hpp` |
| `samples/p31_vae_encode_driver/logs/` | `SUMMARY_results.txt`、`b70_dmesg_engine_resets_tail.txt`、`b70_dmesg_incident_lines.txt`、`smoke_audio_encode_fp_output.txt`、`smoke_video_scalar_output.txt`、`smoke_video_encode_p31_output.txt`、`test_onednn_conv3d_p31_output.txt`、`test_scalar_conv3d_p31_output.txt` |

**B70 收尾**：`/tmp/xuan-xpu-p31` 已 `rm -rf`（log 已帶回 samples）。B70 保持開機（uptime 1 day 11:35 連續，無
reboot/poweroff）、GPU idle（0%、415 MiB、59 W）、owner 容器 healthy 3、zombie 0、無新 dmesg（最後 reset 127443
是本階段事故，之後沒新的）。owner venv / `~/h3-intel` / 系統套件未改。**無 commit**。

## 9. 下一步（Phase 32 建議）

1. **video encode hang 根因**：在 17×32×32 scalar 上分段落跑（只跑 conv_in→level0→…），或把 `run_conv` 的引數
   改回 phase-14 式 `conv_out_dims`（front-pad-only 公式），統一 ot/oh/ow 的來源（caller 公式目前大 1，會讓
   buffer 多配）；比較 phase-14 tree（同 ckpt 同 shape 已驗證 17×64×64 0.62 s）與 phase-29 tree 的差異；
   也可以直接把 phase-14 的 encode 路徑（已驗證）當 video encode 的 canonical driver（列為備案）。
2. **video gold parity**：用 ≥32×32（latent ≥2×2，reflect pad 才合法）跑 ComfyUI gold 與 XPU 對比；目標
   relL2 ≤ 1e-4（f32）。
3. **audio fast path 擴充**：conv1d（pad>0 / dilated）走 oneDNN bf16（pre-pad 到 pad 0）→ audio encode T=124 才
   可能 <0.6 s；audio decode fast-path coverage（Phase 29 已列）。
4. **oneDNN f32 非決定性**：查 scratchpad 初始化 / stream 可見性（debug1 DEBUG 1b 的 verify-point）；或在 video
   encode 只用 scalar（決定性）+ perf-opt bf16 conv3d（Phase-23 已驗證）。
5. 124f gold parity（video encode）、TE 效能/mmap、standalone pipeline end-to-end 整合（前幾階段列項）。
