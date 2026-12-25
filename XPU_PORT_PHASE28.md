# XPU 第二十八階段：xpu-vae-perf-opt BF16 fast-path 整合進 video VAE decoder（item 102）

日期：2026-12-23（UTC）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_PHASE15.md`（video VAE decoder 366 s/39f、2988 s/124f）、`XPU_PORT_PHASE23.md`
（xpu-vae-perf-opt BF16 9/9 PASS）、`XPU_PORT_PHASE24.md`（F16 fail-closed）、`XPU_PORT_PHASE27.md`。

**本階段一句話**：把 NIMNIM `xpu-vae-perf-opt` 的 BF16 fast path（oneDNN bf16 linear／
flash-tiled `attention_bf16`）以可選設定接進 **Phase-15 真正在做 366 s 的那棵 video VAE
decoder**（`xpu/phase15/xpu-av-vd`），並發現 Phase-15 baseline 每個 transformer block
都白跑一次 scalar `launch_rmsnorm_linear`（~390 ms/block × 36 = ~14 s/tile）→ 修掉後
real 39f 512×768 decode **39.8 s（修前 366 s 的 9.2×）**、開 BF16 fast path **33.2 s**
（目標 ≤60 s **達標**、比 Phase 15 快 **11.0×**、比 gold CPU 308 s 快 9.3×；relL2 1.25e-2、
finite、reset 24→24、0 zombie）。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **快照/來源** | ⚠️ **重大發現**：`xpu/phase27/snapshot/xpu-av-vd` 是 bot-2 的 **1195 行「簡單 prototype」**（`decode_chunk` 用 f32+bf16 混的 legacy kernel、無 `decode_tile_raw`／`plan_workspace_bytes`／`VideoScratch`），**不是** Phase-15 做出 366 s/2988 s 數字的那棵樹。那個 2674 行的 Phase-15 hardened 樹（`xpu/phase15/xpu-av-vd`，含 oneDNN f32 GEMM + batched-attention + tiled decode）只在 `xpu/phase15/` 裡（928 行 `sycl_kernels.cpp`、215 行 header）。本階段以 **`xpu/phase15/xpu-av-vd` 為 base** 複製成 `xpu/phase28/work/xpu-av-vd` 後整合；`xpu/phase27/snapshot/` 未動。`xpu-vae-perf-opt` 用 phase27 snapshot 並套 debug1 的 **context guard**（`rt.ctx`；見 §1）。 |
| **patches** | `xpu/phase28/patches/p28_av_vd_fastpath_integration.patch`（1167 行；av-vd + config + adapter + tests）、`p28_vpo_context_guard.patch`（33 行；perf-opt 的 device+context 引擎 guard）。 |
| **整合了什麼** | (a) `VideoVaeDecoderConfig::use_vae_fastpath`（預設 **false**）＋ `set_use_vae_fastpath()`；(b) BF16 linear bridge：`gemm_nt_bf16_cached()`（每個 block 的 qkv/out/w1/w2 權重 + bias 在 `fastpath_prepare()` **一次轉 bf16 快取**，~4.83 GB；activation f32→bf16、bf16 GEMM（oneDNN，f32 累加）、輸出 bf16→f32；scalar/oneDNN-f32 `gemm_nt` 完整 fallback）；(c) `attention_bf16`（perf-opt flash-style tiling，Q/K/V bf16 → out bf16 → f32；**取代**原本 413 MB f32 scores buffer 的 `dnnl_attn_scores`+`softmax_rows`+`dnnl_attn_pv`；失敗才 fallback 回 Phase-15 f32 路徑）；(d) **修正**：Phase-15 每 block 無條件跑 scalar `launch_rmsnorm_linear`（~390 ms/block）→ 只在 `!onednn_enabled()` 才跑（oneDNN 路徑本來就重算 rms_norm+GEMM）；(e) parallel `launch_softmax_rows`（work-group/row，256 lanes、local `local_accessor` reduction；results 相同）；(f) debug hooks `P15_STAGE_TIMING`、`P15_BLOCK_WAIT`。 |
| **沒整合** | `swiglu_ffn_bf16`（Phase-15 FFN 是 ff_w1 (2F) 堆疊 gate+up → swiglu_act → ff_w2，perf-opt 的 swiglu 是 w1/w2/w3 3-matrix，layout 不合；f32 w1/w2 GEMM 已改走 BF16 linear，swiglu_act 0.56 ms 不重）；`conv3d`（post_quant_conv 1×1×1 只有 24×24×T，很小）；`proj_out`/`x_embedder` linear 未走（很小）；`rvq`/`attn_projection`/`conv1d`/`convT1d`（audio/encode 用，本階段未動）；audio VAE、video/audio encode 未整合。 |
| **F16 / debug1** | F16 保持 fail-closed（`kF16FastPathEnabled=false`；**沒有**跑 F16 GPU 路徑）。debug1 已含在 phase27 snapshot（F16 gate + rvq in-order + `f16_output_check` 強化）；我們把 debug1 的 **context guard**（`OneDnnRt::ctx`，`rt.dev != q.get_device() || rt.ctx != q.get_context()` → fallback）套進 snapshot（`p28_vpo_context_guard.patch`）。 |
| **host 測試** | `test_av_vd_fastpath_wiring`（新，g++ + host stub + vpo_host.o）：**20/20 PASS**（config 預設 false、BF16 config、FP32 停用、F16 fail-closed、mgr.configure、workspace helper、無 oneDNN 時 linear 回 false+err fallback contract）；`test_vae_perf_opt`：**127/127 PASS**（無 regression）；B70 `icpx -fsycl -O3`：`sycl_kernels.o`、`av_vd_xpu.o`（`-DXPU_AV_VD_USE_VAE_FASTPATH=1 -DXPU_USE_ONEDNN=1 -DXPU_USE_XMX_KERNELS=1`）、`vae_perf_opt.o`、5 支 driver 全 **BUILT**。 |
| **GPU 合成** | 合成 ckpt（dim=128、2 layers、F=256、z=24、patch 4×16×16；true geometry 規則）：t=2 h=4 w=4 → base 57–59 ms、fast **11–14 ms**、relL2 **1.49e-4**、maxabs 1.5e-5、finite、fastpath **TAKEN**（M=37 K=128 N=384）；t=1 h=8 w=8 → relL2 **1.53e-4**；都 PASS。 |
| **GPU 真 weights（單 tile）** | owner ckpt `…/vae/minimax_h3_video_vae_fp16.safetensors`（唯讀；probe 5.5 s、stage 0.74 s、weight_bytes **9,694,125,312**）：t=1 h=4 w=4 base 264 ms / fast 230 ms **relL2 9.42e-3**；t=2 h=8 w=8 base 1241 / fast 1156 **relL2 8.74e-3**；t=7 h=16 w=16（seq=1797，Phase-15 真 tile）**修前** base 15245 / fast 14858（relL2 1.12e-2）→ **修 wasted-rmsnorm 後** base **1742 ms** / fast **1398 ms**（relL2 1.25e-2、maxabs 0.60、finite）；fastpath **TAKEN**（hit 1 M=1797 K=2048 N=6144；hit 100 M=1797 K=8192 N=2048）。 |
| **GPU 真 weights（full 39f 512×768）** | `decode()` tiled（t_lat=12,h=32,w=48；frames=39；ws **1,127,993,600 B**；weight_bytes 9.69 GB）：**fast 33.15 s**（nonfinite=0、min 0.1278 max 1.0000、PASS）；**base（修後 f32 路徑）39.79 s**；**Phase 15 = 366.3 s**、gold CPU = 308.3 s → fast 比 Phase 15 **快 11.0×**、比 gold **快 9.3×**、**目標 39f ≤60 s 達標**。base 修後也 9.2×（全來自 wasted-rmsnorm 修正）。 |
| **微 bench** | oneDNN 2026.1 M=1797：qkv f32 4.8 → bf16 **0.6 ms (8.0×)**；out 0.7/0.1 (6.5×)；w1 6.2/0.8 (8.0×)；w2 2.8/0.4 (7.2×)。perf-opt `attention_bf16` seq=1797,H=32,D=64：**5.0 ms**（ws 200 MB）。stage timing（fast, l=1）：qkv 9.1、rms_norm2 8.4、attention 6.2、qk_rope 1.6、w1 1.5、w2 0.9、swiglu 0.6、resid 0.1 ms → ~28.8 ms/block。 |
| **VRAM / 安全** | 真 weights：9.69 GB f32 + bf16 weight cache **~4.83 GB** + scratch **~218 MB**（linear bridge；含 attention 轉換 buffer 後需 ~187 MB）+ ws 1.13 GB ≈ **15.9 GB**（<24 GiB ✓）。每個 GPU run 單一 process、單一 in-order queue、device USM；`run_gated_p28.sh` 前後 xpu-smi/dmesg/zombie/docker。**全部 reset 24→24、oops 0→0、zombie 0→0、healthy 3、GPU 回 idle（228–415 MiB）**。無 crash、無 segfault、無 engine reset、無 Oops、無 zombie；B70 全程開機（uptime 1 day 7:59，無 reboot）。 |
| **事故/停止** | **0** 次 new xe Engine reset、0 次 crash。無 Oops。所有 GPU job 一次一個、都有 timeout 與 gated wrapper。 |
| **交付** | `XPU_PORT_PHASE28.md`（本檔）、`xpu/phase28/work/{xpu-av-vd,xpu-vae-perf-opt}`（modified trees，= patch 後）、`xpu/phase28/patches/{p28_av_vd_fastpath_integration.patch,p28_vpo_context_guard.patch}`、`samples/p28_vae_fastpath/{scripts/*,logs/*}`。B70 `/tmp/xuan-xpu-p28` **已 `rm -rf`**。無 commit。 |

---

## 1. 快照與來源（先講一個重要落差）

### 1.1 `xpu-av-vd`：phase27 snapshot ≠ Phase-15 那棵樹

- `xpu/phase27/snapshot/xpu-av-vd`（= phase16..27 snapshot）是 bot-2 的 **1195 行 simple prototype**：
  `decode_chunk(d_z, d_rgb_out, batch, t, h, w, ws, bytes)` 全 f32、legacy bf16 legacy kernel、
  `plan_device_bytes(max_tile_batch, chunk_latent_t, h, w)`；**沒有** `decode_tile_raw` /
  `decode_chunk_final` / `plan_workspace_bytes` / `decode()` tiled / `VideoScratch`。
- `xpu/phase15/xpu-av-vd` 是 **2674 行**的 Phase-15 hardened 樹（oneDNN f32 GEMM、batched
  attention + softmax、`decode()` vendor tiled/temporal、`VideoTables`、`plan_workspace_bytes`、
  `weight_bytes`、`P15_VERBOSE`…），就是做出 366 s/2988 s 數字的那棵樹。
- Phase-15 樹在 phase16 快照時就沒進 snapshot（snapshot 收的是 bot-2 當時的 tarball）。
  本階段**以 phase15 樹為 base**，複製到 `xpu/phase28/work/xpu-av-vd/` 後整合；snapshot
  的 simple 樹不動。若之後要回填 canonical snapshot，需把 phase28 patch 套到 phase15 樹。

### 1.2 `xpu-vae-perf-opt`

- 用 `xpu/phase27/snapshot/xpu-vae-perf-opt`；NIMNIM debug1 tarball 的 F16 fail-closed、
  `f16_output_check` 強化、rvq in-order gate **已在** snapshot（debug1 是較舊的返工作版本，
  snapshot 是 Phase 22/24 之後的修訂版）。
- 額外把 debug1 的 **context guard** 接進來：`OneDnnRt` 加 `sycl::context ctx`，engine 建好時
  綁 `q.get_device()` + `q.get_context()`，之後 `rt.dev != q.get_device() || rt.ctx != q.get_context()`
  → fail（fallback）。理由（debug1 NOTES §DEBUG 1b）：同一 device 不同 SYCL context 的 queue
  會讓 oneDNN engine kernel 碰到別 context 的 USM → libze GPF/bcs reset 類 driver fault。
  patch：`xpu/phase28/patches/p28_vpo_context_guard.patch`（33 行）。
- **F16 仍 fail-closed**：`kF16FastPathEnabled=false`，本階段沒有跑任何 F16 GPU 路徑。

### 1.3 B70 前置（第一次 GPU 之前）

`uptime 1 day 7:35`（無 reboot）、GPU util 0%、GPU mem 228–415 MiB、power 59 W、
zombie 0、healthy=3、reset **24**、oops **0**、`xpu-smi discovery` normal。工具鏈 oneAPI
2026.2.1（`icpx -fsycl` DPC++ 20260201）、dnnl 2026.1.1（`/opt/intel/oneapi/dnnl/2026.1/lib/libdnnl.so.3.13`）。
模型：`/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors`
（唯讀；5.2 GB fp16；probe 轉 f32 後 weights **9,694,125,312 B**）。

---

## 2. 整合設計

### 2.1 config / 開關

- `VideoVaeDecoderConfig::use_vae_fastpath = false`（預設，Phase-15 行為不變）。
- `VideoVaeDecoderXpu::set_use_vae_fastpath(bool)`。
- `#ifdef XPU_AV_VD_USE_VAE_FASTPATH`（CMake：`XPU_AV_VD_USE_VAE_FASTPATH=ON` +
  `VAE_PERF_OPT_DIR=…` → `XPU_USE_ONEDNN=1` / `XPU_USE_XMX_KERNELS=1`，附 `target_sources`
  `vae_perf_opt.cpp` 與 dnnl link）— 沒有定義時 adapter 完全不編入（host build 安全）。
- 每個 op 都 fail-soft：`gemm_nt_bf16_cached()` / `gemm_nt_bf16_fastpath()` / `attention_bf16`
  回 false → 印一次 fallback 訊息（`P15_VERBOSE=1`）→ 使用 Phase-15 f32 路徑（`gemm_nt`
  走 oneDNN f32 matmul，否則 scalar `launch_gemm`）。

### 2.2 接上的 op（BF16）

| op | 原 Phase-15（f32） | 整合後（BF16 fast path） | layout 適配 |
|---|---|---|---|
| per-block to_qkv GEMM | `launch_rmsnorm_linear`（**scalar 白跑**）+ `launch_rms_norm` + `gemm_nt(qkv…)`（oneDNN f32） | `gemm_nt_bf16_cached(qkv_bf, qkv_b_bf)` | weight [3D,D] f32→bf16 一次快取；bias 寬度 VPO `{1,N}`（per-column）✓；activation f32→bf16；out bf16→f32 |
| per-block to_out GEMM | `gemm_nt(attn, out_w, out_b)` | 同上（cached out_w/out_b） | 同上 |
| per-block ff.w1 GEMM | `gemm_nt(tmp, w1, b1)` N=2F | 同上（cached w1/b1） | 同上 |
| per-block ff.w2 GEMM | `gemm_nt(mid, w2, b2)` K=F | 同上（cached w2/b2） | 同上 |
| per-block attention | `dnnl_attn_scores`（f32 413 MB scores）→ `launch_softmax_rows` → `dnnl_attn_pv`，失敗才 scalar `launch_attn_bidir` | `vpo.attention_bf16(Q_bf,K_bf,V_bf,out_bf, seq, seq, heads=32, hd=64, causal=false)`（flash-style tiling，scale 內建 1/√D = 1/8 = decoder 的 scale）；out bf16→f32；失敗才回 f32 路徑 | Q/K/V [seq,heads,hd] 與 perf-opt 的 [Sq,H,D] 相同；per-token [seq,dim] 同序 ✓；causal=false（bidirectional）✓ |
| softmax_rows | scalar 1 WI/row（377 ms 級的候選） | parallel WG/row（256 lanes、local `local_accessor` reduction） | 數值定義相同；因 BF16 attention 已取代該路徑，改動不影響 fast path；f32 fallback 也用 parallel 版本 |

**沒有接**：`swiglu_ffn_bf16`（perf-opt 是 w1/w2/w3 3-matrix；Phase-15 是 ff_w1 堆疊 2F +
`launch_swiglu_act` + ff_w2 → layout 不合；w1/w2 GEMM 已由 BF16 linear 接走，swiglu_act
只 0.56 ms）；`conv3d`（post_quant_conv 只有 24×24·T）；`proj_out` / `x_embedder`（小）；
`rvq` / `attn_projection` / `conv1d` / `convT1d`（audio / encode，本階段未動）。

### 2.3 發現並修掉的 Phase-15 浪費

- 每個 block 先無條件跑 scalar `launch_rmsnorm_linear(q, x, norm1, eps, qkv_w, qkv_b, qkv, seq, dim, 3*dim)`：
  jobs = seq·3·dim = 1797·6144 ≈ 11 M work-items，每個 loop 2·dim（2048）→ ~45 GFLOP scalar
  → **~390 ms/block × 36 = ~14.0 s / tile**；然後 oneDNN 路徑又重算 `rms_norm` + GEMM。
  Phase-15 的 366 s/39f（18 tiles × ~15.15 s）幾乎都被這個吃掉了。
- 修：只在 `!onednn_enabled()`（P15_NO_ONEDNN）才跑 scalar 版（保留為 fallback/參考）。
  修後單 tile 15,245 → **1,742 ms**（base）；fast path → **1,398 ms**。
- 這也解釋了為什麼 BF16 GEMM 在修前只有 2.5% 增益（GEMM 只佔 tile 的 ~3%），修後 GEMM 佔比
  升高（qkv 9.1、w1 1.5、w2 0.9 ms / block），BF16 帶來 ~20% tile 增益。

### 2.4 安全/資源檢查（靜態）

- 每個 kernel：perf-opt helper kernel 皆 `for_each_1d` chunk ≤ 98,304 WI；新 parallel
  softmax_rows：WG=256 lanes、≤384 WG/launch（≤98,304 WI）。
- device pointer：perf-opt 對每個 USM 參數 `check_device_ptrs`（device/shared）；
  scratch 由 decoder `sycl::malloc_device` 配置。pinned staging 不變（weights 仍 host 一次
  上傳；BF16 cache 用 `f32_to_bf16_dev` device kernel 在 `fastpath_prepare` 內一次轉換）。
- workspace 界限：`Bf16LinearScratch::plan_bytes(M,K,N)` 作為 per-call 下限；scratch 大小
  `kFpRows=4096` worst linear（~218 MB）與 attention 需求（~187 MB for seq 1797）都在
  `fp_scratch` 內；大於 4096 rows 時 per-call plan 檢查回 false → f32 fallback。
- VRAM：真 weights 9.69 GB + bf16 weight cache 4.83 GB + scratch 0.22 GB + ws 1.13 GB
  ≈ **15.9 GB**（<24 GiB）；合成 ckpt 很小。實測 xpu-smi 前後都是 228–415 MiB（idle）。

---

## 3. 建置 / host 測試（B70，CPU）

```bash
source /opt/intel/oneapi/setvars.sh
# host stub (sycl_host_stub.hpp = xpu-superbuild/common/sycl/sycl.hpp)
g++ -std=c++20 -O1 -I hoststub -I xpu-vae-perf-opt/include -c xpu-vae-perf-opt/src/vae_perf_opt.cpp -o build/vpo_host.o
g++ -std=c++20 -O1 -I hoststub -I xpu-av-vd/include -I xpu-vae-perf-opt/include \
    test_av_vd_fastpath_wiring.cpp build/vpo_host.o -o build/test_wiring
g++ -std=c++20 -O1 -I hoststub -I xpu-vae-perf-opt/include \
    xpu-vae-perf-opt/tests/test_vae_perf_opt.cpp build/vpo_host.o -o build/test_vpo_host
# icpx -fsycl (B70)
icpx -fsycl -O3 -std=c++17 -I xpu-av-vd/{include,src} -c xpu-av-vd/src/sycl_kernels.cpp -o sycl_kernels.o
icpx -fsycl -O3 -std=c++17 -DXPU_AV_VD_USE_VAE_FASTPATH=1 -DXPU_USE_ONEDNN=1 -DXPU_USE_XMX_KERNELS=1 \
     -I xpu-av-vd/{include,src} -I xpu-vae-perf-opt/include -I /opt/intel/oneapi/dnnl/2026.1/include \
     -c xpu-av-vd/src/av_vd_xpu.cpp -o av_vd_xpu.o
icpx -fsycl -O3 -std=c++20 -DXPU_USE_ONEDNN=1 -DXPU_USE_XMX_KERNELS=1 ... -c xpu-vae-perf-opt/src/vae_perf_opt.cpp
# link drivers with -L/opt/intel/oneapi/dnnl/2026.1/lib -ldnnl -Wl,-rpath,...
```

| test | 結果 |
|---|---|
| `test_av_vd_fastpath_wiring`（新，`xpu/phase28/work/xpu-av-vd/tests/`） | **passed=20 failed=0** |
| `test_vae_perf_opt`（perf-opt host regression） | **passed=127 failed=0** |
| icpx 編譯 `sycl_kernels.cpp` / `av_vd_xpu.cpp`（fastpath on）/ `vae_perf_opt.cpp` | BUILT（無 error） |
| drivers：`smoke_vd`（合成）、`smoke_vd_real`（單 tile）、`smoke_vd_full`（full decode）、`gemm_bench`、`attn_bench` | BUILT |

> host test 用 superbuild host stub（`-I hoststub` 的 `sycl/sycl.hpp`）；`XPU_USE_ONEDNN`
> 未定義下 `linear_bf16` 回 false + err，即 fallback contract。

---

## 4. GPU 測試矩陣（全部 gated：一次一個 process、in-order queue、device USM）

判讀：`fastpath TAKEN` = `VaePerfOptXpu` 回 true（`P15_VERBOSE=1` 的 `vae fastpath taken`
行）；`relL2` = fast vs base（f32）輸出；`finite` = nonfinite==0。

### 4.1 合成（synthetic ckpt：dim=128, 2 layers, F=256, z=24, patch 4×16×16, heads=2）

| shape (t h w) | n_out | base ms | fast ms | relL2 | maxabs | finite | fastpath | 結果 |
|---|---|---|---|---|---|---|---|---|
| 2 4 4 | 98,304 | 57.4–59.3 | 11.0–14.6 | **1.49e-4** | 1.5e-5 | yes | TAKEN (M=37 K=128 N=384) | PASS |
| 1 8 8 | 196,608 | 59.9 | 11.3 | **1.53e-4** | 1.5e-5 | yes | TAKEN (M=69 K=128 N=384) | PASS |

### 4.2 真 weights（owner ckpt；單 tile，`decode_tile_raw`）

| shape (t h w) | seq | base ms | fast ms | relL2 | maxabs | finite | fastpath | 結果 |
|---|---|---|---|---|---|---|---|---|
| 1 4 4 | 21 | 264 | 230 | 9.42e-3 | 1.71e-2 | yes | TAKEN (M=21 K=2048 N=6144) | PASS |
| 2 8 8 | 133 | 1241 | 1156 | 8.74e-3 | 4.25e-2 | yes | TAKEN (M=133 …) | PASS |
| 7 16 16（修前） | 1797 | 15245 | 14858 | 1.12e-2 | 0.50 | yes | TAKEN (M=1797) | PASS |
| **7 16 16（wasted-rmsnorm 修後）** | 1797 | **1742** | **1398** | **1.25e-2** | 0.60 | yes | TAKEN (M=1797 K=2048 N=6144; K=8192 N=2048) | **PASS** |
| **full decode 39f 512×768（t_lat=12,h=32,w=48）** | — | **39.79 s**（修後 base f32） | **33.15 s** | n/a（各 mode 一次；tile parity 見上） | — | nonfinite=0 | TAKEN | **PASS；≤60 s 達標** |

- 真 weights 單 tile 的 fastpath 失敗 fallback 訊息在 `P15_VERBOSE=1` 無出現 → 真的走 fast path。
- Stage timing（fast, l=1）：qkv 9.1 ms、rms_norm2 8.4、attention 6.2、qk_rope 1.6、w1 1.5、
  w2 0.9、swiglu 0.6、resid 0.1 → ~28.8 ms/block；36 blocks + norm/proj ≈ 1.4 s/tile。
- 39f full：18 tiles × ~1.4 s ×（含 blend/memcpy）≈ 33.15 s。

### 4.3 微 bench

| bench | 結果 |
|---|---|
| oneDNN M=1797 f32 vs bf16（`gemm_bench`） | qkv 4.8→0.6 ms (8.0×)、out 0.7→0.1 (6.5×)、w1 6.2→0.8 (8.0×)、w2 2.8→0.4 (7.2×) |
| perf-opt `attention_bf16`（`attn_bench`） | seq=1797 H=32 D=64：**5.0 ms**（ws 200 MB；flash tiling BQ≤512/BK≤2048） |

### 4.4 與 Phase 15 / 23 對比

| 項目 | Phase 15（f32） | Phase 28（修 + BF16 fast path） | 倍率 |
|---|---|---|---|
| 39f 512×768 decode | **366.3 s** | **33.15 s**（base 修後 39.79 s） | **11.0×**（base 修後 9.2×） |
| 單 tile 15 s → | 15245 ms | 1398 ms | 10.9× |
| gold CPU（39f） | 308.3 s（wall）/ 66 min user | — | 比 gold 快 9.3× |
| 124f 1344×768 | 2988.8 s | （未跑；以 39f 等比估 ≈ 33.15×196/18 ≈ 361 s ≈ 6.0 min → 目標 ≤8 min 預期達標，**本階段未實測**） | — |
| Phase 23 | BF16 9/9 op smoke PASS（合成，relL2 ≤2.3e-3） | 沒碰 F16；BF16 用於 real decoder（relL2 1.25e-2，bf16 級） | — |

> 註：relL2 1.25e-2 比 Phase 23 小 shape 的 2e-3 大，因為 real 36-layer 深堆疊 + 每個 linear
> 都做 bf16 捨入 + attention bf16；finite、無 NaN、與 f32 的差距維持在 bf16 級。Phase-15 的
> gold relL2 是 ~2e-4（f16 ckpt f32 upcast 的數值級）；BF16 fast path 後相對 f32 baseline
> 為 1.25e-2（若要比 gold 需再比，本階段 time 內未做）。

---

## 5. 安全 / 事故 / 停止

- **0** 次 new xe Engine reset（reset 24→24 全程）、0 Oops、0 zombie、healthy=3、GPU 回 idle。
- 每個 GPU job：`run_gated_p28.sh <timeout> <cmd>`：pre/post xpu-smi + uptime + zombie +
  healthy + dmesg reset/oops 計數；reset 增加 rc 99、zombie 增加 rc 98 立即停手。全部 rc=0。
- 沒有 crash / segfault / OOM；沒有重啟/停 owner 容器；沒有 poweroff/reboot（uptime 連續）。
- B70 結束時：uptime 1 day ~8:00、GPU idle、reset 24、oops 0、zombie 0、healthy 3。

### 限制 / 注意（給後續）

1. `xpu/phase27/snapshot` 的 av-vd 是 1195 行 simple tree，不是 Phase-15 樹；如需 canonical
   snapshot 回填，請把 `phase15/xpu-av-vd` + 本階段 patch 套一次（phase28 的 work tree 已含）。
2. 本階段 `decode_tile_core` 的 debug hooks（`P15_STAGE_TIMING`/`P15_BLOCK_WAIT`）預設關閉，
   不留 runtime 成本（env 檢查）。
3. `attention_bf16` 的 workspace 是從 `fp_scratch` 借的；tile 很大（seq > 4096）時
   per-call plan 檢查會回 false → 走 Phase-15 f32 路徑（安全 fallback）。小 shape / 大 seq
   都應測（大 seq 尚未在 fast mode 實測）。
4. BF16 weight cache 是 +4.83 GB 的 VRAM（總 ~15.9 GB）；若要在 124f（ws 1.45 GB、tile batch
   更大）跑，需重算 `plan_device_bytes`/`fastpath_prepare` 的界限（目前 kFpRows=4096 對
   t_lat=37 的 tile seq 可能是 37×... → 需確認；未實測 124f）。
5. `gemm_nt_bf16_cached` 只覆蓋 per-block 4 個 linear；`proj_out` / `x_embedder`、
   `swiglu_ffn_bf16`（layout 不合）、audio / encode 未接。

---

## 6. 下一步（建議）

1. **正式回填 canonical**：把 `phase28/work/xpu-av-vd`（= phase15 + p28 patch）與
   `phase28/work/xpu-vae-perf-opt`（+ context guard）寫回 snapshot 系譜（不動 bot-2；
   記得 phase16..27 snapshot 的 av-vd 是 simple tree 落差的說明）。
2. **124f 1344×768**：用 `smoke_vd_full` 跑 t_lat=37 h=84 w=48（ws 1.45 GB、196 tiles）驗證
   ≤8 min 與 VRAM（15.9 GB + ws 1.45 GB ≈ 17.4 GB 仍 <24 GiB；kFpRows 需調大或改 per-call
   plan），並比 gold（Phase 15 gold 約 2693 s）。
3. **對 gold**：用 `p15_gold_video.py`（owner venv/ComfyUI 唯讀）對 39f fast 輸出做 relL2
   vs gold（本階段只比 f32 baseline）。
4. **audio / encode 整合**：`xpu-audio-vae-encode` 的 conv1d/AttNProjection/RVQ 與
   `xpu-video-vae-encode` 的 conv3d 走 perf-opt BF16（Phase 23 已 op-level PASS）；audio VAE
   decode 的 conv1d/convT1d（Phase 15 0.21–0.6 s）。
5. **`swiglu_ffn_bf16` adapter**（3-matrix 需要把 Phase-15 的 stacked 2F 拆 gate/up，或走
   w1/w2 GEMM + silu epilogue）；`proj_out`/`x_embedder` BF16。
6. **TE XMX/mmap、standalone pipeline** 仍待接（前幾階段列項）。
7. 若要更快的 BF16 GEMM，檢查 oneDNN bf16 matmul 是否走 XMX optimum（微 bench 已 8×），
   或嘗試 joint_matrix（perf-opt 的 attention 已是 flash tiling）；parallel softmax 在 f32
   fallback 上的增益未單獨量測。

---

## 7. 交付物（路徑）

| 路徑 | 內容 |
|---|---|
| `XPU_PORT_PHASE28.md` | 本報告 |
| `xpu/phase28/work/xpu-av-vd/` | phase15 av-vd + p28 整合（modified：`include/xpu_av_vd_xpu.hpp`、`src/av_vd_xpu.cpp`、`src/sycl_kernels.cpp`、`CMakeLists.txt`、`tests/test_av_vd_fastpath_wiring.cpp`、`tests/smoke_vd_fastpath.cpp`、`tests/smoke_vd_real.cpp`） |
| `xpu/phase28/work/xpu-vae-perf-opt/` | phase27 snapshot + context guard（`src/vae_perf_opt.cpp`） |
| `xpu/phase28/patches/p28_av_vd_fastpath_integration.patch` | diff（phase15/xpu-av-vd → phase28/work/xpu-av-vd，1167 行） |
| `xpu/phase28/patches/p28_vpo_context_guard.patch` | diff（phase27 snapshot → phase28 work perf-opt，33 行） |
| `samples/p28_vae_fastpath/scripts/` | `test_av_vd_fastpath_wiring.cpp`、`smoke_vd_fastpath.cpp`、`smoke_vd_real.cpp`、`smoke_vd_full.cpp`、`gemm_bench.cpp`、`attn_bench.cpp`、`run_gated_p28.sh`、`sycl_host_stub.hpp` |
| `samples/p28_vae_fastpath/logs/` | `SUMMARY_results.txt`、`smoke_vd_*`、`smoke_vd_real_*`、`smoke_vd_full_*`、`gemm_bench_*`、`attn_bench_*`（pre/post/output） |

**B70**：`/tmp/xuan-xpu-p28` 結束時 **已 `rm -rf`**（`/tmp/p28_logs` 的內容已帶回 samples）。
B70 保持開機、GPU idle、owner 容器 healthy、0 zombie、reset 24、oops 0。**無 commit**。
