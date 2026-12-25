# XPU 第二十九階段：VAE fast-path 124f 驗證、gold parity 與 audio/encode fast-path 整合（item 103）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）· B70 全程開機（uptime 連續 1 day 8:46）
前置：`XPU_PORT_PHASE28.md`（video VAE decoder BF16 fast path：39f 33.15 s、relL2 1.25e-2）、
`XPU_PORT_PHASE15.md`（video decoder 366.3 s/39f、2988.8 s/124f）、`XPU_PORT_PHASE23.md`
（xpu-vae-perf-opt 9/9 op smoke PASS）、`XPU_PORT_PHASE24.md`（F16 fail-closed）。

**本階段一句話**：把 Phase 28 的 video VAE decoder fast path 實測到 **124f 1344×768（274.85 s、
nonfinite=0、PASS；對 Phase 15 2988.8 s 快 10.9×、對 gold CPU 2693.7 s 快 9.8×）**；證實
plug-in **relL2 1.25e-2 是 fast(bf16) vs f32 base**（Phase 28 的數字；不是 vs gold，gold 的 f32 parity
是 2.3e-4 級）；把 `xpu-vae-perf-opt` BF16 fast path 接到 **audio VAE decode/encode**（xpu-av-vd）、
**xpu-audio-vae-encode** 與 **xpu-video-vae-encode** 並以小 shape 合成/真 weights 驗 parity；
過程中撞到一次 **測試 driver 在 host deref device pointer → segfault + 2 次 xe ccs/bcs engine reset
（reset 24→26）**，靜態分析確認是 test-driver bug（非 library），修正後音訊全部 PASS。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **124f 1344×768 fast decode** | `smoke_vd_full t_lat=37 h=84 w=48 mode=fast`（Phase-28 樹、real ckpt、f32 upcast 9,694,125,312 B）：probe 5.45 s、stage 0.78 s、ws **1,472,948,480 B**、**274.85 s**、frames=124、**nonfinite=0**、min 0.0000 max 1.0000、**PASS**。對 Phase 15 的 **2988.8 s = 10.9×**、對 gold CPU 2693.7 s = 9.8×；每 tile 1.40 s（196 tiles；與 39f tile 1.40 s 相同）。xpu-smi 實測 **~17.6 GiB** peak（<24 GiB ✓；weight 9.69 GB + bf16 cache 4.83 GB + ws 1.45 GB + scratch）。reset 24→24、oops 0、zombie 0、healthy 3、GPU 回 idle。 |
| **39f tile parity 重測** | `smoke_vd_real t=7 h=16 w=16 both`（real ckpt）：base 2865 ms、fast 1533 ms、**relL2 1.253423e-2**、maxabs 0.604、nonfinite=0、PASS（fast vs f32 base；與 Phase 28 的 1.25e-2 相同）。 |
| **fast-path relL2 來源（量化）** | Phase-28/29 的「relL2 1.25e-2」= **BF16 fast path 輸出 vs f32 baseline（Phase-15 樹 f32 路徑，同一 ckpt）** 的相對 L2。Phase-15 樹的 **f32 vs gold** 是 **2.32e-4（124f full）/2.33e-4（39f full）**、tile ~2.3e-4（§4.1）。所以 **fast vs gold ≈ sqrt(relL2_base_gold² + relL2_fast_base²) ≈ 1.25e-2**（fast-base 主導；bf16 8-bit mantissa × 36 層堆疊）。本階段 **沒有重跑 39f/124f gold**（gold CPU：39f 308 s、124f 2693.7 s；2.32e-4 的 f32 vs gold 是 Phase 15 已有的 XPU-vs-gold 量測；fast vs gold 以 f32-base 為中介推導，未另跑 gold）。 |
| **audio VAE fast path（xpu-av-vd）** | `AudioVaeConfig::use_vae_fastpath`（預設 false）＋ `set_use_vae_fastpath()`；adapter：conv1d（stride1/pad0/dil1）、conv_transpose1d（stride2，含 BigVGAN pad：primitive full-output + crop + f32 bias）、AttnProjection linear（pre_block gemm）、RVQ。**真 audio ckpt**：decode t=2 relL2 **4.57e-3**（base 33.1 / fast 57.9 ms）、t=39 **6.11e-3**（214.7 / 246.1 ms）、t=124 **3.55e-3**（603.8 / 620.0 ms）；encode samples=1600 **1.48e-2**（base 279.6 / fast **83.1 ms, 3.4×**）、samples=99200 **1.52e-2**（805.7 / 739.0 ms）；全部 finite、0 nonfinite、PASS。⚠️ audio **decode** fast path 目前 only dec_in_proj (k=1 pad0) + stride2 upsample convT1d 可接 → 與 scalar 相比**沒有變快**（t=124 ~3% 慢）；audio **encode** 的 gemm/conv1d(k=1) 接上後 T=2 **3.4×**、T=124 1.09×。 |
| **audio encode adapter 的 bug 修正** | `perf-opt conv_transpose1d_bf16` 的 **bias 只落在 k=0 位置（i*2）**，不是每個輸出位置（Phase 23 smoke 的 reference 就是照這個 convention 寫的）。第一次接上時 audio decode relL2 變 **3.65e-2 / 6.67e-2**；`smoke_audio_op_check` 隔離證實：pad=0 **no-bias relL2=3.12e-3**（bf16 級、OK）、**with-bias 3.19e-1**。**修法（bridge 內）**：pass `bias=nullptr` 給 perf-opt，轉回 f32 後自己加 bias（`out[g] += b[(g/oFull)%Cout]`）→ relL2 回到 4.6e-3/6.1e-3/3.5e-3。padded crop math 本身（crop [pad, pad+oL)）no-bias 下正確。 |
| **audio decode / encode 覆蓋** | audio decode：`dec_in_proj` conv1d (k=1,pad0) + 5 個 stride-2 upsample convT1d（padded → crop）可走 BF16；conv_pre/conv_post（pad 3）、`k=1` 但 pad≠0 的 resblock conv、stride-5 upsample（2 個 stage）皆 fallback scalar（perf-opt convT1d 只有 stride 2；conv1d 只有 pad 0）。audio encode（av-vd）：conv1d k=1 pad0（residual unit 的 `w2`、mean_proj）、pre_block gemm（qkv/attn_proj/proj/mlp/…）。 |
| **xpu-audio-vae-encode / xpu-video-vae-encode** | 兩者**原本是未綁 weights 的 skeleton**（`stage()` 是 TODO；snapshot 沒有任何 GPU driver）。本階段加 `use_vae_fastpath` 開關 + BF16 bridge（audio：conv1d + RVQ；video：conv3d stride1/pad0 + 顯式 pad 前置），**icpx -fsycl 編譯 OK**（fastpath define 與預設 build 都 OK）；host stub build OK。**未跑 GPU**（沒有 driver、stage skeleton、時間）。 |
| **host / compile 測試** | B70 g++ 13.3 host stub：`test_av_vd_fastpath_wiring` **20/20**、`test_vae_perf_opt` **127/127**、新 `test_av_vd_audio_fastpath_wiring` **19/19**、`xpu-audio-vae-encode` test **24/24**。icpx -fsycl -O3：av-vd（fastpath+oneDNN）OK、vae-perf-opt OK、audio-vae-encode fastpath OK、video-vae-encode fastpath OK、sycl_kernels（av-vd/audio-encode）OK。 |
| **事故** | ⚠️ **1 次事件**（§5）：我新寫的 `smoke_audio_op_check` test driver 在 host 直接 deref device USM pointer `tmp`（讀 `tmp[(i/oL)*oFull+(i%oL)]`）→ **SIGSEGV** + **2 次 xe engine reset**（ccs guc6 Faulted Address 0xc001ffb90000、bcs guc10）→ **reset_count 24→26**。靜態分析（objdump + 程式碼）確認是 test-driver bug（不是 library）；修 driver（先 memcpy tmp 回 host）後重跑 OK。之後所有 GPU run reset 維持 26。全程無 Oops、無 zombie、healthy 3、GPU 回 idle。 |
| **交付** | `XPU_PORT_PHASE29.md`（本檔）、`xpu/phase29/work/{xpu-av-vd,xpu-vae-perf-opt,xpu-audio-vae-encode,xpu-video-vae-encode}`、`xpu/phase29/patches/{p29_av_vd_audio_fastpath,p29_audio_vae_encode_fastpath,p29_video_vae_encode_fastpath}.patch`、`samples/p29_vae_fastpath2/{scripts/*,logs/*}`。 |

---

## 1. 快照與來源

- `xpu/phase29/work/xpu-av-vd` = `xpu/phase28/work/xpu-av-vd`（= phase15 + p28 patch）+ **本階段 p29 patch**。`xpu-vae-perf-opt` = phase28 work（無改動；只保留 context guard）。
- `xpu/phase29/work/xpu-audio-vae-encode`、`xpu-video-vae-encode` = `xpu/phase27/snapshot/` 的同一份（未改）+ p29 patch。
- B70 工作區：`/tmp/xuan-xpu-p29/work`（phase-28 樹，跑 124f/39f tile）、`/tmp/xuan-xpu-p29/work_p29`（本階段修改樹，跑 audio 測試）。**結束已 `rm -rf /tmp/xuan-xpu-p29`**（見 §7）。
- B70 前置：uptime 1 day 8:08（開機）、GPU 0%、228–415 MiB、power 59 W、zombie 0、healthy 3、reset **24**、oops 0。oneAPI 2026.2.1（icpx -fsycl）、dnnl 2026.1.1。owner 容器未動；無 commit。

### 1.1 124f 的 workspace / tile 幾何（確認 Phase-28 的估算)
`plan_workspace_bytes(37,84,48)` = **1,472,948,480 B**（≒1.37 GiB；與 Phase 15 的 1.452 GB 數字接近、因為 formula 相同）。
tile plan：H=84·16=1344, W=48·16=768 → split_tiles(1344,256,64,16)→ y=[0,176,352,528,704,896,1088], yl=256×7, yov=[80,80,80,80,64,64]；
x=[0,160,336,512], xl=256×4, xov=[96,80,80] → **ny=7, nx=4**、28 tiles/chunk。temporal chunk：t_lat=37 → 7 chunks（tokens_chunk_size=5, overlap=2）→ **196 tiles**。
每 tile seq = 7·16·16+4+1 = **1797**（同 39f tile）→ 每 tile 1.40 s（fast）= 196×1.40 = 274 s ✓（相位 28 的 39f 是 18 tiles×1.40=25 s + blend/copy→33.15 s；124f 的 blend/copy 比例較小）。
**kFpRows=4096 ≥ 1797** → 124f（每 tile seq 1797）不會觸發「scratch 不夠→fallback」；`P15_VERBOSE=1` 的 `vae fastpath taken` 確認 fast 路徑 TAKEN（Phase 28 §4 已記錄）。

## 2. 124f 實測（new，§0 的細節）

| 指標 | 數值 |
|---|---|
| 指令 | `smoke_vd_full minimax_h3_video_vae_fp16.safetensors 37 84 48 fast`（gated wrapper，timeout 2400 s） |
| probe / stage | 5.45 s / 0.78 s |
| ws / weight_bytes | 1,472,948,480 B / 9,694,125,312 B |
| frames | 124（decode_output_frames(37)=124） |
| **fast_s** | **274.85 s** |
| nonfinite / min / max | **0** / 0.0000 / 1.0000 |
| xpu-smi peak（during） | **~17.6 GiB**（17,458–17,644 MiB 觀測；<24 GiB ✓） |
| reset / oops / zombie / healthy | 24→24 / 0 / 0 / 3（前後皆同） |
| 對 Phase 15 | **10.9×**（2988.8 s） |
| 對 gold CPU | **9.8×**（2693.7 s） |
| 對 Phase-28 39f fast | 33.15 s（18 tiles）→ 124f 196 tiles：274.85 s = 1.40 s/tile，與 39f 相同 |

> **124f 沒有做 fast vs 124f gold 的逐像素 relL2**（gold CPU 一次 ~45 min；本階段時間內未跑）。
> 已做的 parity：（a）39f tile fast-vs-f32-base relL2 1.25e-2（本階段重測，見 §0）；（b）Phase-15 的 124f f32-vs-gold relL2 2.32e-4、39f f32-vs-gold 2.33e-4（既有數據，見 `XPU_PORT_PHASE15.md` §3.2）；（c）fast 路徑與 f32 base 是同一棵樹、同一 tile/ckpt，差異只來自 BF16 boundary（linear GEMM + attention）。因此 fast-vs-gold 的合理估計 = ≈1.25e-2（bf16 級，未直接量測；若要直接量測，需 ~45 min gold CPU）。
> 124f output 的 min/max 0..1 是 finalize 後、與 Phase 15 一致。

### 2.1 relL2 1.25e-2 的來源（明確化）
- **不是** fast vs gold。是 **fast（BF16）vs base（f32, Phase-15 樹）**：同一 ckpt（f16→f32 upcast）、同一 tile（t=7 h=16 w=16, seq=1797）、同一組 weights。
- 差異來源：per-block 4 個 linear GEMM 的 input/weight→bf16 捨入（f32 acc）、BF16 `attention_bf16`（Q/K/V bf16、P bf16、acc f32）、output bf16 RNE；36 層深堆疊累積。合成小 ckpt（dim=128, 2 layers）是 1.5e-4；real 36 層為 1.25e-2。Phase-15 f32 vs gold 是 2.3e-4（f16 ckpt 的 f32 級）。所以「fast vs gold」大致 ~1.25e-2（以 f32-base 為中介，未直測）。
- 已知：Phase 28 的 `relL2 1.12e-2`（修 wasted-rmsnorm 前）→ 修後 1.25e-2；本階段重測 1.253e-2 一致。

## 3. 音訊 / encode fast-path 整合（Phase 29 新）

### 3.1 `xpu-av-vd`（audio VAE decode/encode）— adapter 細節
- **開關**：`AudioVaeConfig::use_vae_fastpath`（預設 false；`set_use_vae_fastpath(bool)`）。`#ifdef XPU_AV_VD_USE_VAE_FASTPATH` 包起來（B70 build）。
- **state**：`Impl` 加 `VaePerfOptXpu vpo` + `fastpath_ready` + `fp_scratch`（16 MiB device scratch，lazy `fastpath_prepare()`）。
- **bridge**（f32 → bf16 轉換 → perf-opt → 轉回 f32；全在 caller workspace/scratch，無隱藏 alloc）：
  | op | 條件 | 註 |
  |---|---|---|
  | `conv1d_bf16_bridge` | stride 1、pad 0、dilation 1（perf-opt conv1d 的硬限制） | audio decode：`dec_in_proj` (k=1)；audio encode：residual unit 的 `w2` (k=1)、`mean_proj` (k=1) |
  | `convt1d_bf16_bridge` | stride 2、含 BigVGAN pad（`pad=(k-stride)/2`） | perf-opt 只做 stride 2/pad 0、full 輸出長度 `2(L-1)+Kw`；bridge 跑 full、f32 轉出、**crop [pad, pad+oL)**（`oL=2(L-1)+Kw-2p`）並 **自己加 bias**（見 §3.4 bug）。stride 5 的 2 個 upsample stage → fallback |
  | `attnp_bf16_bridge` | `xpu-av-vd` 的 AttnProjection（pre_block 的 `attn_proj`/`proj` 等是 `gemm_nt`）→ 以 `attn_projection_bf16` | 這個 bridge 在 av-vd 的 audio decode 沒有用到（audio decode 沒有 AttnProjection）；encode 的 pre_block 用 `linear_bf16_bridge`（`gemm_nt` → `linear_bf16`）|
  | `rvq_bf16_bridge` | `rvq_quantize_bf16`（音訊 RVQ；av-vd 的 encode 沒有 RVQ；獨立 `xpu-audio-vae-encode` 有） | av-vd 未呼叫；獨立模組用 |
  | `linear_bf16_bridge` | `gemm_nt` 的 pre_block 線性（qkv/attn_proj/proj/w0/w1/w2） | audio encode |
- **flip 點**：audio decode 的 `conv1d`/`convT1d` lambda（`c.use_vae_fastpath && im->fastpath_ready` 且 pad/dil 符合）先試 bridge，失敗就 scalar；audio encode 的 `conv1d`/`gemm` lambda 相同。失敗時 `P15_VERBOSE=1` 印一次 `audio conv1d/convT1d fastpath fallback: …`。
- **fallback**：任何失敗（no oneDNN、workspace 不夠、shape、non-device pointer、非 in-order queue、dtype 不合）→ `false` → 原 scalar SYCL kernel；f32 baseline 預設不變（`use_vae_fastpath=false`）。

### 3.2 `xpu-audio-vae-encode`（獨立 DAC encoder module）與 `xpu-video-vae-encode`
- 兩份 snapshot 都是 **stage() skeleton**（`stage()` 未綁 weights、unused weights；沒有 GPU driver）。本階段加：`use_vae_fastpath` 開關、`#ifdef XPU_AUDIO_VAE_ENCODE_USE_VAE_FASTPATH` / `#ifdef XPU_VO_USE_VAE_FASTPATH` 的 bridge（audio：`conv1d` + RVQ；video：`conv3d` with 顯式 pad：causal front + reflect spatial；per-conv fallback）。**編譯 OK**（icpx，fastpath on/off；host stub on/off）。
- **video encode 的注意**：padded conv3d → perf-opt conv3d 只 stride1/pad0；bridge 先 materialise padded input（causal front zeros + spatial reflect pad）再 bf16 conv3d；`fuse_silu=true` 的 conv（scalar fused）**不接**（fallback）。**未跑 GPU**。
- **audio encode module note**：`stage()` 未綁 weights，所以沒有跑 GPU；只做 compile + host 24/24 test。

### 3.3 測試矩陣（本階段 GPU，全部 gated wrapper、一次一個 process）
| test | shape | base | fast | relL2 | maxabs | finite | 結果 |
|---|---|---|---|---|---|---|---|
| `smoke_vd_full` 124f | t_lat=37,h=84,w=48 | — | **274.85 s** | （vs f32 base 未在 124f 跑；tile 1.25e-2） | — | 0 nonfinite | **PASS** |
| `smoke_vd_real` 39f tile | 7,16,16 | 2865 ms | 1533 ms | **1.253e-2** | 0.604 | 0 | PASS |
| `smoke_audio_fastpath` decode | t=2 | 33.1 ms | 57.9 ms | **4.57e-3** | 3.69e-3 | 0 | PASS |
| 〃 | t=39 | 214.7 ms | 246.1 ms | **6.11e-3** | 8.35e-3 | 0 | PASS |
| 〃 | t=124 | 603.8 ms | 620.0 ms | **3.55e-3** | 6.60e-3 | 0 | PASS |
| 〃 encode samples=1600 | T=2 | 279.6 ms | **83.1 ms (3.4×)** | **1.48e-2** | 3.06e-2 | 0 | PASS |
| 〃 encode samples=99200 | T=124 | 805.7 ms | 739.0 ms | **1.52e-2** | 8.10e-2 | 0 | PASS |
| `smoke_audio_op_check` convT1d bridge | N=2,C=32,L=5,Cout=48,Kw=8,pad=3 | — | — | (see §3.4) | — | — | 隔離測試 |

- 音訊 base = scalar f32 path（Phase-15 樹；既有 vs gold：decode 1.3–1.7e-5、encode 2.3–4.0e-6）；fast = use_vae_fastpath on。所以上述 relL2 是 fast-vs-scalar（bf16 級）。
- audio decode fast 沒有比 scalar 快（t=124 620 vs 604 ms；t=2 58 vs 33 ms，cold 314 ms）；原因是只有 `dec_in_proj` (k=1 pad0) 與 5 個 stride-2 upsample convT1d 接到，且 bf16 轉換+compaction kernel 在 decode 這種小 shape 上 overhead 是主導。**audio encode 的 3.4× (T=2)** 來自 pre_block 的 `gemm_nt` 全接 + k=1 conv1d。

### 3.4 隔離測試 + 事故（細節）
- `smoke_audio_op_check`（新，samples/p29_vae_fastpath2/scripts/）：先做 **scalar convT1d vs host brute force** → relL2 1.5e-7 ✓；再做 **perf-opt convT1d (pad=0) vs scalar**：**with bias 3.19e-1、no bias 3.12e-3** → 證實 **perf-opt conv_transpose1d_bf16 的 bias 只作用在 k=0 位置（i*2）**（`dst` 的 k=0 tap 帶 bias memory；k>0 taps 用 sum post-op），與 scalar 每個輸出位置都加 bias 不同。padded case（crop）with bias 2.88e-1、no-crop 1.29（crop 是必要的）。
- **修正**：bridge 呼叫 perf-opt 時 `bias=nullptr`，在 f32 轉出後（pad=0）或在 compaction kernel 內（padded）加 `b[(row)%Cout]`。修後 audio decode relL2 **4.6e-3 / 6.1e-3 / 3.5e-3** ✓。
- ⚠️ **事故（第 1 次）**：`smoke_audio_op_check` 第一版在 host 直接讀 `tmp[(i/oL)*oFull + (i%oL)]`（`tmp` 是 device USM pointer）→ **SIGSEGV**（`segfault at ffffeaab54c70004`，objdump 確認是 host 讀 device pointer）→ 同 process 死時 GPU in-flight → **2 次 xe engine reset**：`Engine reset: engine_class=ccs guc_id=6 state=0x289`（Faulted Address 0xc001ffb90000）+ `engine_class=bcs guc_id=10`；**reset_count 24→26**。無 Oops、無 zombie、GPU 立即 idle、owner 容器 healthy 3。**靜態分析後**：這是 test-driver 的 bug（host deref device pointer；phase-15 的 encode 也有同類 incident），不是 library；修 driver（先 `q.memcpy` tmp 回 host）後重跑（reset 維持 26、oops 0、zombie 0、healthy 3）。之後所有 GPU run 皆 reset 26→26。

## 4. 與 Phase 15 / 28 對比

| 項目 | Phase 15（f32） | Phase 28（修+rmsnorm + BF16） | Phase 29 |
|---|---|---|---|
| 39f 512×768 decode | 366.3 s | 33.15 s | —（未重跑；樹相同） |
| 124f 1344×768 decode | **2988.8 s** | （未跑；估 ~361 s） | **274.85 s**（10.9× Phase 15；9.8× gold） |
| 39f tile vs f32 base | — | relL2 1.25e-2 | 1.253e-2（重測） |
| f32 vs gold | 2.32e-4（124f）/2.33e-4（39f） | — | （沿用 Phase 15 數據） |
| audio decode t=124 | 0.60 s（vs gold 1.7e-5） | — | 0.604/0.620 s（scalar/fast）；fast relL2 3.55e-3 vs scalar |
| audio encode t=124 | 0.93 s（vs gold 4e-6） | — | 0.806/0.739 s；fast relL2 1.52e-2 |
| audio encode t=2 | — | — | 0.280/0.083 s（3.4×）；relL2 1.48e-2 |

## 5. 安全 / 事故 / 停止

- **vRAM**：124f 17.6 GiB peak（<24 GiB）；audio ~415 MiB；owner 容器沒動；單 process / 單 in-order queue / device USM。
- **事故**：見 §3.4 —— 1 次（test-driver host deref → segfault + 2 次 engine reset；reset 24→26）；**靜態分析、修 driver、重跑**後無新增。**無 Oops、無 zombie、healthy 3、GPU idle、uptime 連續**（無 reboot/poweroff）。
- 所有 GPU job 一次一個（gated wrapper：pre/post xpu-smi/dmesg/zombie/docker；reset 或 zombie 增加會 rc 99/98 停手）。本階段用 `run_gated_p28.sh`（p29 沿用同一支）。
- **停止/限制**：
  1. audio decode fast path 的覆蓋不足（conv1d 只 pad0、convT1d 只 stride2）→ 目前不建議開（沒有 gain）；要真正加速需把 perf-opt conv1d 擴充到 pad>0（pre-pad）或加更多 op。
  2. video encode / audio encode module 是 skeleton（`stage()` 未綁 weights，無 GPU driver）→ 只做到 compile + host test；沒跑 GPU。
  3. 124f 沒有做 fast-vs-gold 逐像素 relL2（需要 ~45 min gold CPU）；以 1.25e-2（fast vs f32 base）+ 2.32e-4（f32 vs gold）推導。
  4. F16 沒跑（fail-closed `kF16FastPathEnabled=false`）；沒碰 F16 GPU 路徑。
  5. 沒 commit；owner venv/vendor/系統沒改。

## 6. 下一步（Phase 30 建議）
1. **sparse perf2 A/B**（前幾階段列項）、TE 效能/mmap、standalone pipeline end-to-end。
2. **audio decode fast path 的 gain**：perf-opt conv1d 增加到 pad>0（pre-pad 到 stride1/pad0）＋ convT1d stride 5（BigVGAN 的前 2 個 stage）→ 才可能把 audio decode（0.6 s）壓到 <0.3 s；否則 audio decode 就維持 scalar（目前 f32 已比 gold 快 ~5×）。
3. **audio encode module / video encode module**：補完 `stage()` 綁 weights（或直接以 av-vd 的 encode 路徑當 canonical），加 GPU driver 才能實測 fast path。
4. **124f vs gold 直測**（若時間允許）：gold CPU ~45 min；或只做 frames 抽樣。
5. optional：BF16 fast path for `proj_out`/`x_embedder`（video decoder 的線性目前 f32）。

## 7. 交付物（路徑）與 B70 收尾
| 路徑 | 內容 |
|---|---|
| `XPU_PORT_PHASE29.md` | 本報告 |
| `xpu/phase29/work/xpu-av-vd/` | phase28 work + p29 audio fastpath（`include/xpu_av_vd_xpu.hpp`、`src/av_vd_xpu.cpp`、`tests/test_av_vd_audio_fastpath_wiring.cpp` 新） |
| `xpu/phase29/work/xpu-vae-perf-opt/` | phase28 work（無改） |
| `xpu/phase29/work/xpu-audio-vae-encode/`、`xpu-video-vae-encode/` | phase27 snapshot + p29 fastpath 開關/bridge |
| `xpu/phase29/patches/p29_av_vd_audio_fastpath.patch` | 551 行（av-vd：header + audio bridge/encode hooks） |
| `xpu/phase29/patches/p29_audio_vae_encode_fastpath.patch` | 199 行 |
| `xpu/phase29/patches/p29_video_vae_encode_fastpath.patch` | 168 行 |
| `samples/p29_vae_fastpath2/scripts/` | `smoke_vd_full.cpp`、`smoke_vd_real.cpp`、`test_av_vd_fastpath_wiring.cpp`、`test_av_vd_audio_fastpath_wiring.cpp`、`smoke_audio_fastpath.cpp`、`smoke_audio_op_check.cpp`、`sycl_host_stub.hpp`、`run_gated_p28.sh`、`b70_p29_*.sh`、`run_p29_full124.sh` |
| `samples/p29_vae_fastpath2/logs/` | `SUMMARY_results.txt`、124f（output/pre/post）、39f tile（output/pre/post）、audio fastpath、op_check |

**B70**：`/tmp/xuan-xpu-p29` 結束時 **已 `rm -rf`**（logs 已帶回 samples）。B70 保持開機、GPU idle（0%）、owner 容器 healthy 3、0 zombie、**reset 26**、oops 0。**無 commit**。
