# XPU 第十階段：長序列 chunked DiT forward（xuan `forward_body_chunked` 語意）與 Spark 評估

日期：2026-12-22 · 執行者：xuan-xpu-port worker（task `task_557bbb0f3977`）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_POC.md` … `XPU_PORT_PHASE9.md`、`docs/PORTING_XPU.md`。
所有數字皆同一張 B70（Arc Pro B70 32GB，oneAPI 2026.2.1 / dnnl 2026.1.1 / owner venv 唯讀）實測；owner venv / ComfyUI / 系統套件皆唯讀，未修改；**沒有** poweroff/reboot 由我執行（B70 的 reboot 由協調者用 SSH/WOL 做）；owner 容器健康。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **做了什麼** | 新增 `xpu/phase10/`：`p10_long_dit.cpp`（long-sequence chunked DiT C ABI：`p10_open/reset/upload/forward/…`，**一個 process 一個 p6/p10 handle**，重用 p5/p6/p7 的 weights / prologue / oneDNN int8 GEMM / qk-rope / 輸出層；長序列以 row chunk R 分塊：KV 儲 f16 [Sp,inner]×2 常駐、Q-chunk 經 omni sidecar `sdp_fp16` 做 attention、chunked MLP、chunked final layer）、`p10_build.py`、`make_inputs.py`、`p10_run.py`（dense / chunk 兩種模式，**分 process**）、`spark_ref.py`/`spark_ref_real.py`（xuan 風格 Spark/Sol 的 torch 參考原型，品質用）。`XPU_PORT_PHASE10.md`（本文件）。 |
| **長序列設計** | 對照 xuan `h3_block.cpp::forward_body_chunked` / `h3_modules.cpp`（chunked FinalLayer、`kMaxProjChunkTokens=16384`）/ `attn_dense_wmma.hip`（`attn_kv_workspace` / `attn_q_chunk_workspace` / `attn_dense_wmma_qchunk`）/ README（`S > 96K` Q-chunked、kLongSeqAttnChunkRows=16384、mlp chunk 16384）。我們做 row chunk R：x [S,5376] bf16 常駐；K/V f16 [Sp,inner]×2（Sp=ceil64(S)）常駐；chunk 緩衝 [R,21504] qkv、[R,7168] attn、[R,28672] fc1、[R,5376] delta、[R,21504] i8、[R,inner]×2 f16 q/o、alpha ones。Attention = omni sidecar `sdp_fp16`（與 p7 bridge 同一個 dlopen'd owner artifact，Apache-2.0；參數逐項對齊 p7：normAlpha=ones [H*D] f32、V 預縮放 2^-3（可調 P10_VSCALE）、輸出 ×1/vscale、K/V zero-pad 至 ceil64(S)、q_len=rows / kv_len=S、H/H heads）。Final layer 以 chunk：modulate→f32 [R,hidden] + 96/32-wide fp32 linear（target rows 用 row-list；**row list 係 device copy**，見下）。 |
| **正確性（parity vs dense，`P5_ATTN=f16` = p7 bridge `sdp_fp16`）** | **bit-exact**：S=884（nlayers=1/2，chunk=512/884）、S=4838（nlayers=2 chunk=1024；nlayers=50 chunk=8192）→ hidden-after-L1 / video / audio outputs `relL2 0.0, neq 0`（同一批輸入、分 process 跑）。vscale=2^-12 版本亦 bit-exact。**注意**：dense 若唔設 `P5_ATTN=f16` 會用 omni bf16 sidecar（3.7e-2 relL2 級）→ 差值 0.5% 係由此而來，唔係 chunked 問題。直接 ctypes 呼叫 sidecar `sdp_fp16`（q_len=512, kv_len=884）對 fp32 torch SDPA relL2 5.7e-2（隨機 N(0,1) fp16 accumulator 級）。 |
| **速度（B70，50 層 chunked，vscale=2^-12）** | **S=4,838**：chunk 1,832 ms（attn 465、kv 526、mlp 504、其餘 338）vs dense f16 1,407 ms（chunked 1.30×，多咗一次 KV pass）。**S=22,726**（768×768 124f）：12.26 s（attn 6.52、kv 2.19、mlp 2.12、final 49 ms），ws 1,552 MiB，總 20,023 MiB。**S=38,710（真正 1344×768 124f，見下）**：**27.0–27.5 s**（attn 17.5–17.9、kv 3.65、mlp 3.5、final 82 ms），chunk=8192 peak **23,378 MiB**（ws 2,844 MiB）/ chunk=4096 peak 22,878 MiB（ws 2,158 MiB）。**S=149,184**（合成：1344×768 124f + text 111,474）：**293.9 s**（attn 256.4、kv 13.6、mlp 14.5、final 96 ms），chunk=2048 ws 6,009 MiB、peak **26,745 MiB**（26.1 GiB），冇 OOM，輸出有限。 |
| **記憶體預算** | Full-tensor dense（p6）workspace at S=149,184 ≈ 22.5 GB（x 1.53 GiB、qkv 5.97 GiB、attn 1.99、fc1 7.96、delta 1.49、qi8 2.99、cos/sin 55 MiB）+ p7 f16 attention scratch 12.2 GiB → 唔可能同 19.4 GB weights 一齊. Chunked：見上表；weights 19.37 GB（18,471 MiB 量度）+ cond 1.6 GB + ws（chunk 2048 6,009 MiB；chunk 4096 2,158 MiB @38.7k；8192 2,844 MiB @38.7k）。 |
| **Sequence length 重要更正** | 真正 **1344×768 124f 的 packed S = 38,710**（video tokens = 37 × (768/16/2) × (1344/16/2) = 37×24×42 = **37,296** + audio 414 + text；ComfyUI `patchify_video` patch (1,2,2)、`PackedLayout`）。Phase-5 報告的 149,184 = 37×48×84 忘記除 2×2 patch 因子。xuan 的 1088p 243f S=147,740 = 72×34×60+810+50（同一 patchify）。本階段兩個都測：S=38,710（真 124f）與 S=149,184（合成像，對應任務目標；亦可見 1920×1088 243f ≈147,740）。 |
| **Spark 評估** | 只做**設計/可行性/品質參考原型**（未 port SYCL/XMX kernel；保留 dense fallback）。xuan 的 Spark/Sol 係「固定 64-block、block-mean proxy 分數 → top-k（+ diag±1 + sink）→ 未選中塊 pooled tail（v_blk_sum）→ selected-block exact attention + online merge」，唔係官方 Spark-H3 的 Reblock+Reweight。torch 參考原型 `spark_ref.py` 在真實 layer-0 q/k/v（S=884）量到：topk_ratio=1.0 → relL2 3e-7（≈ dense）、0.5 → 8.9e-2、0.2 → 0.217、0.1 → 0.249；隨機 q/k（S=1024）：0.2 → 0.655。XPU 可行性：preprocess（block mean/sum）+ proxy（小 GEMM）+ top-k select（histogram）+ block-list dense attention + tail merge；預估 S=149k 20% exact → attention FLOPs 減 ~5×（256 s → ~51 s）+ proxy/select 開銷，但 accuracy 係近似（xuan 端到端用 PSNR 衡量）；工作量 ~300–500 行新 SYCL 代碼 + 測試（約 1–2 日）；triton-xpu 仍缺 `Python.h`/ze headers（phase 4 記錄），未試編譯。 |
| **Crash 事故（重要）** | 4 次 B70 xe Oops（`general protection fault` in `drm_pagemap_zdd_destroy [drm_gpusvm_helper]` ← `do_swap_page` ← user page fault），每次留 Zl 僵屍 python（PPID 1）佔 VRAM、需協調者 SSH/WOL reboot。**Root cause**：p10 第一版 `p10_final_layer` 的 gather kernel（id 9835）用咗 `list.data()+base`（**host std::vector pointer**，唔係 device copy）→ GPU 讀 host 位址 → xe GPU fault → 該 host page 被 migrate 去 VRAM（device-private）→ 之後 Python/CPU touch 到 → `do_swap_page` → `drm_pagemap_migrate_to_ram` → Oops。**已修**：kernel 改用 device copy（dvr/dar + base）；另外修好 ws alloc 的 byte/element 混淆（2×/4× over-allocation；S=884 225→121 MiB，S=149k 14→7 GiB 級）並加 pinned-host staging（`sycl::malloc_host`）做 h2d、單 handle 檢查、失敗釋放、`P10_STOP_AFTER=kv|attn` bisect 開關。修好後：dense control、chunk KV/attn stop、full forward、S=4838/22726/38710/149184 **全部 exit 0、GPU 回 idle 228 MiB、冇 zombie、冇 Oops**。 |
| **限制/下一步** | vscale：S=149k 用 sidecar f16 accumulator 默認 0.125 會喺 ~layer 35 開始 fp16 overflow（8M inf、5,996 NaN rows、hidden absmax 8.7e5）→ 用 `P10_VSCALE=2^-12`（outscale 4096，power-of-two 無損）→ 全層有限；S≤38.7k 用 0.125 亦可（但要留意層 49 outlier）。chunked 比 dense 慢 30%（S=4838，多一次 KV pass）→ S 細時用 dense，S 大時用 chunked（門檻 ~20k+）。Dense attention FLOPs 仍主導（S=149k: attn 256 s/step，87%）→ 若真要做 124f 149k 級全片，需要 Spark/稀疏或 context window。**真正 1344×768 124f 只需 S=38,710 → 27 s/step、23.4 GiB 峰值可行**（8 steps ≈ 216 s + VAE）。 |

**一句話**：長序列 chunked 路徑（xuan `forward_body_chunked` 語意：Q-chunk f16 attention via omni sidecar、chunked MLP、chunked final layer）已實作、對 dense（`P5_ATTN=f16`）**bit-exact**；真 1344×768 124f（S=38,710，更正 phase-5 的 149,184）50 層 **27 s/step、峰值 23.4 GiB**；合像 S=149,184 亦 **唔 OOM（峰值 26.1 GiB、294 s/step、有限、vscale=2^-12）**；Spark 只評估值到 xuan-Sol 近似嘅品質代價（topk 0.2 → relL2 0.22）同 ~5× attention 潛在減量，未 port kernel；事故 root cause 係我們傳咗 host pointer 入 GPU kernel，已修。

---

## 1. 背景與長序列設計（讀 xuan 語意 → 預算 → 最小改動）

### 1.1 來源（只讀）
- xuan（repo 內 `src/`）：`src/models/h3/h3_block.cpp` `forward_body_chunked`（KV Pass 1 stats chunk → `launch_attn_kv_reduce_stats` → KV Pass 2 `launch_attn_preprocess_kv_chunk`（K int8/V fp8 quant、Spark block stats）→ Q chunk loop：prologue + qkv GEMM + rope + `launch_attn_dense_wmma_qchunk`/`launch_attn_spark_wmma_qchunk` + out-proj + gated residual → chunked MLP `launch_fused_rmsnorm_mod_convrot_quant_i8` + fc1 + swiglu + fc2 + residual）；`h3_block.hpp`（`kLongSeqAttnThreshold = 96000`、`kLongSeqAttnChunkRows = 16384`、`resolve_mlp_chunk_tokens`（S>84000 → 16384））；`h3_model.cpp`（`run_step`：chunked 模式唔用 HIP Graph / 唔用 kv-reuse；`alloc_seq_len = max(seq_len_, opts.max_seq_len_hint)`，act_arena 一次過 alloc）；`h3_modules.cpp`（chunked FinalLayer：`kMaxProjChunkTokens=16384`，modulate→f32→linear per chunk）；`src/kernels/attn_dense_wmma.hip`（`bind_attn_kv_workspace`：`k_i8 [H,NK*64,128]`、`v_t_fp8 [H,NK,128,64]`、`k_scale/partial stats`（kStatChunks=128）、`bind_attn_q_chunk_workspace`（q_i8/q_scale per Q chunk）、`attn_preprocess_kv_chunk`、`launch_attn_dense_wmma_qchunk`）；`attn_common.hpp`（kAttnBr/kAttnBc=64、kAttnD=128、workspace 指標表）；`README.md`（「Native Ultra-Long 1088p Two-Pass … lifting Spark attention ceiling … with Q-chunked long-sequence attention (`S > 96K`), prefix-only `d_h_static_`, and chunked `FinalLayer` projections — 10.1s (243f, S=147,740) and 15.1s (362f, S=219,536) … 25.0–26.9 GiB peak, zero OOM, zero offload」）。
- ComfyUI 唯讀語意：`comfy/ldm/minimax/model.py` `patchify_video(patch_size=(1,2,2))`、`unpatchify_video(latent_t, lat_h//2, lat_w//2, …)`、`PackedLayout`；`comfy_extras/nodes_minimax_h3.py` `_av_latent`（video `[B,24,latent_t,H//16,W//16]`）、`EmptyMiniMaxH3LatentAV`（預設 1344×768、124f → 17k+5 → latent_t 37、audio_t 207）；`comfy/ldm/minimax/model.py` 的 `_forward` 的行數細節（phase-5/6 已對過）。

### 1.2 序列長度（更正 phase-5）
- 1344×768、124f → frame_count 124（17k+5）、latent_t=37、latent_h=768/16=48、latent_w=1344/16=84 → video tokens = 37 × (48/2) × (84/2) = 37×24×42 = **37,296**；audio rows = 2×207 = 414；text = L（e.g. 1000）→ **S = 38,710**。
- Phase 5 寫的 149,184 = 37×48×84（**漏咗 2×2 spatial patch 除 4**）。驗證：同 `patchify_video` 一致；xuan 的 1088p 243f S=147,740 = latent_t 72 × (68/2) × (120/2) = 72×34×60=146,880 + audio 810 + text 50。所以 149,184 唔係 124f 1344×768 的 S（係 37×48×84 漏除 4）；本階段照任務目標仍然做一個 **S=149,184 的合成 case**（text 111,474 + audio 414 + video 37,296）測「S>96K」級，而真正 1344×768 124f 用 S=38,710 測。

### 1.3 記憶體預算（S=149,184 為例）
Full-tensor dense p6 workspace（`alloc_ws`）：x 1.49 GiB、qkv [S,21504] bf16 5.97 GiB、attn 1.99 GiB、fc1 [S,28672] bf16 7.96 GiB、delta 1.49 GiB、qi8 [S,21504] 2.99 GiB、qscale/mod_row/final_mod_row 小、mod6/raw_adaln/te 細、cosf/sinf 55 MiB → 合計 ≈ **22.4 GiB**；再加 p7 f16 attention scratch（q,k,v,o f16 + pad ≈ 4×S×inner×2 ≈ 11.4 GiB）→ 唔可能同 weights（19.37 GB blocks=18,471 MiB + cond 1.6 GB=1,525 MiB）共存 32 GiB → OOM。實測 dense 在 S=21,504 用 23,986 MiB（phase 5）。→ **必須 chunk**。
Chunked p10 workspace（量度）：
- 常駐 x [S,5376] bf16：S=149,184 → 1.53 GiB；cosf/sinf [S,48] f32 55 MiB；mod_row/final_mod_row/tvals/te 細；mod6[6] [M*3,5376] bf16（M=1 → 0.17 MiB）+ raw_adaln [M*3,96768] f32。
- KV f16：K、V f16 [Sp,inner]（Sp=ceil64(S)）：S=149,184 → 2×2.0 GiB = **3.98 GiB**；S=38,710 → 1.03 GiB。
- chunk buffers（R rows）：qkv R×21504×2 + attn R×7168×2 + fc1 R×28672×2 + delta R×5376×2 + qi8 R×21504 + qscale R×4 + qf/of R×7168×2×2 → R×(43008+14336+57344+10752+21504+4+28672) B = R×175,616 B：R=2048 → 367 MB；R=4096 → 719 MB；R=8192 → 1.44 GB。
- 量度 ws（`p10_mem_info`）：S=884 R=512 → 121.0 MiB；S=4,838 R=1024 → 357.2 MiB；S=4,838 R=8192 → 996.0 MiB；S=38,710 R=4096 → 2,157.5 MiB；S=38,710 R=8192 → 2,843.5 MiB；S=149,184 R=2048 → 6,009.1 MiB。
- 總計：weights 18,471 MiB（int8 blocks）+ cond 1,525 MiB + ws：S=38,710 → 21,314–22,270 MiB 級；S=149,184 R=2048 → **24,480 MiB**（軟件計）；xpu-smi peak **26,745 MiB**（26.1 GiB）—— 遠低於 32 GiB。
（註：p10 的 weights 估算用 `nlayers*387,361,600` = 18,471 MiB 係無 cond 的；實測 xpu-smi 已包攏。）

### 1.4 哪些階段需要 chunk（與我們的做法）
xuan 做法 vs 我們：
- Attention：xuan 用 2-pass KV（先 stats、再 quant K/V 到 int8/FP8 workspace）+ q-chunk dense/Spark。**我們的 attention 是 f16 sidecar（`sdp_fp16`）**，KV 要 f16 raw（唔係 int8/FP8），所以**單 pass KV build**（prologue norm1+mod+ConvRot → qkv GEMM → qk rmsnorm+rope → gather K/V f16、V×vscale）→ Q chunk loop（重算 prologue+qkv+rope for channel 的 Q 行 → gather Q → sidecar(q_len=rows, kv_len=S) → f16→bf16 ×outscale → convrot → wo GEMM → gated residual）。KV qkv 的 Q 部分係浪費（同 xuan pass 1 一樣各 1/3）。
- MLP：chunked（同 xuan：prologue norm2 → fc1 → swiglu+ConvRot → fc2 → gated residual per chunk）。
- FinalLayer：chunked（modulate→f32 [R,hidden] → 96/32-wide linear per chunk；video rows/chunk 用 sorted row-list slice）。
- Embedding/patch：embed 係一次性（`p6_embed_batch`），唔在 forward loop 入面；`p10_embed_batch` 直接 forward 去 `p6_embed_batch`（同一 handle）。
- AdaLN precompute：M=1（t=0.5）合成輸入我們只用 fixed `tvals`；實際 sampler 中 M≤4，mod6 表細（per layer 重新計，`adaln_linear_f16`+`adaln_split6` 每層一次，同 dense block 一樣）。

---

## 2. 實作（新增檔案，原創 Apache-2.0）

| 檔案 | 說明 |
|---|---|
| `xpu/phase10/p10_long_dit.cpp` | `libp10dit.so`：`p10_last_error/p10_omni_error/p10_open/p10_close/p10_reset/p10_upload/p10_embed_batch/p10_text_rope/p10_forward/p10_attn_bench/p10_mem_info`。內部：`p10_open` → **一次** `p6_open`（同一個 handle 用嚟重用 weights/prologue/oneDNN/rope/adaln/cond；**唔會**再開第二個 handle：第二次 `p10_open` 直接返現有 handle）；dlopen `lgrf_sdp` sidecar（同 p7 bridge 同一個 .so）；`p10_reset(h,S,M,chunk_rows)` → 分配（byte-based `da<T>(bytes)`；見 §5 crash 的 2× bug 修正）；`p10_upload` → pinned-host staging（`sycl::malloc_host`）h2d x/seg/tvals/cos/sin/mod_row/final_mod_row，`adaln_curve_lookup`；`p10_forward` → 50×`p10_block` + `p10_final_layer`；env `P10_ATTN_VARIANT`（0=`sdp_fp16` default、1=`sdp_fp16_fast`）、`P10_VSCALE`（default 0.125=2^-3；**S=149k 要 2^-12**）、`P10_LAYER_ONLY`、`P10_DUMP_DIR/P10_DUMP_LAYERS`、`P10_STOP_AFTER=kv|attn`、`P10_DUMP_ATTN/P10_DUMP_QKVROPE/P10_DBG_LAYER`（debug）。`ms[0..4]` = blocks / final / attention kernel / KV pass / MLP。 |
| `xpu/phase10/p10_build.py` | 由 `xpu/src` + `xpu/phase6/p6_dit.cpp` + `xpu/phase10/p10_long_dit.cpp` 準備 `/tmp/xuan-xpu-p10/src`（B70 `P10_SITE` 可指）。 |
| `xpu/phase10/make_inputs.py` | 合成分塊輸入：`p6_layout.PackedLayout(text_len, latent_t, H/16, W/16, audio_t)` → x bf16 randn [S,5376]、seg（`t_row*3+tag`, tag video 0/text 1/audio 2，M=1）、tvals=0.5、cos/sin [S,48]、vrows/arows、meta.json。 |
| `xpu/phase10/p10_run.py` | `dense <in> <out> [nlayers]`（libp6dit，需 `P5_ATTN=f16` 做 parity 對照）／`chunk <in> <out> [nlayers] [chunk]`（libp10dit）。**兩個 mode 分 process**（一 process 一個 handle）。輸出 video.f32/audio.f32 + tim.json。 |
| `xpu/phase10/spark_ref.py` + `spark_ref_real.py` | xuan-Spark/Sol 語意的 torch 參考原型（block-mean proxy → top-k + diag±1 + sink → pooled tail（v_blk_sum）→ selected-block exact attention + online merge）；只做品質/可行性評估（非 XMX kernel）。 |
| `samples/p10_longseq/` | 實測 logs（dense/chunk parity runs、時間、monitor xpu-smi 取樣）、`parity.json`、`spark_ref.json`。 |
| 重用（唔改） | `xpu/src` phase 2–7 的全部 kernel 檔（xpu_i8_gemm.cpp、fused_prologue_esimd.cpp、adaln_xpu.cpp、attn_p7_bridge.cpp 的 sidecar path 等）透過 `#include "p6_dit.cpp"`（`#define main` 技巧）重用；**冇改動** p5/p6/p7/p8/p9 任何檔。 |

### 2.1 Attention 設計細節（p10）
- KV：`launch_qk_rmsnorm_rope_chunked` 後，以 `gather_qkv_f16_rows` 將 K 行 f16→K buf[row]，V 行 ×vscale → f16→V buf[row]；`zero_kv_rows` 幫 [S,Sp) 補零（同 p7 bridge 的 zero-pad 一樣）。
- Q chunk：`qf` f16 [rows,inner] 由 w.qkv 的 Q 部分（cols 0..inner）gather；sidecar call：`fn(qf, kf, vf, alpha, of, rows, S, HEADS, HEADS, &q)`；`alpha` = ones [inner] f32（sidecar 讀 `normAlpha + headIdx*HD`）。
- 輸出：`out_f16_to_bf16(of, attn, rows*inner, osc=1/vscale)` → bf16；之後和 dense 同一條 convrot → wo GEMM → gated residual。
- 驗證：sidecar 對 `q_len != kv_len` 的正確性 — 直接 ctypes `sdp_fp16`（q_len=512, kv_len=884, alpha ones）對 fp32 torch SDPA relL2 5.7e-2（隨機 N(0,1) fp16；同 phase-7 的 f16 級）；p10 path 與 dense bit-exact（§3）。

### 2.2 Final layer（chunked）
`launch_final_modulate`（p5 的同一 kernel，對 w.x 的 chunk slice + final_mod_row slice）→ mod_buf f32 [R,hidden]；video/audio row list 以 `std::lower_bound` 揀 chunk 內 rows → gather（kernel id 9835，讀 **device** row list：`dvr`/`dar` + base）→ `launch_final_linear`（96/32-wide）→ d2h 行 chunks → 寫入 f32 output。等於 dense `run_final_layer` 的 chunked 版。

---

## 3. 正確性（B70 實測，vs dense `P5_ATTN=f16`）

| 測試 | nlayers | chunk | hidden | video out | audio out |
|---|---|---|---|---|---|
| S=884，chunk=S（`d_c0` vs `d_d0f`） | 1 | 884 | after L0: **relL2 0.0, neq 0** | **0.0 / neq 0** | **0.0 / neq 0** |
| S=884 | 2 | 512 | after L1: **0.0 / neq 0** | **0.0 / neq 0 (73,728)** | **0.0 / neq 0 (512)** |
| S=884，vscale 2^-12 兩邊 | 2 | 512 | — | **0.0 / neq 0** | **0.0 / neq 0** |
| S=4,838（39f 512×768 text 100） | 2 | 1024 | — | **0.0 / neq 0 (442,368)** | **0.0 / neq 0 (4,160)** |
| S=4,838 | 50 | 8192 | — | **0.0 / neq 0** | **0.0 / neq 0** |

（dense 係 `p10_run.py dense` + `P5_ATTN=f16`（p7 bridge sdp_fp16）；chunk 係 `p10_run.py chunk`。全部同一批 input、分 process。`relL2`/`neq` 由 `cmp_f32.py`/`cmp_hidden.py`。）

**注意（幾何 median）**：若 dense run 唔設 `P5_ATTN=f16` → dense 用 omni **bf16** sidecar → hidden L1 relL2 0.45–0.75%、video out 1.27e-2、audio 2.0e-3（與 phase-7 的 bf16 vs fp16 差距一致）→ 呢個唔係 chunked 的差異，係 attention 精度來源。我們另外確認 dense 的 `p6_stage_block` 手動 path 與 chunked 的 qkv-after-rope / attn 輸出亦 **bit-exact**（`ds0/xp_qkv_rope.bf16` vs `dc0/qkvrope.bf16`: relL2 0.0；`xp_attn` vs `attn`: 0.0）→ chunked 的 Q/K/V gather、sidecar 參數、out-proj 全部與 dense 相同；MLP/final layer 亦相同。

**S=149,184 有限性**（vscale=2^-12）：輸出 finite 真（absmax 2.227/1.889，rms 0.387/0.240）。默認 vscale=0.125：NaN（見 §5.2）。

---

## 4. 速度與記憶體（B70）

### 4.1 50 層 chunked（vscale=2^-12 用於 ≥149k；38710 以下 0.125 亦 OK）

| S | case | chunk | blocks ms | attn ms | kv ms | mlp ms | final ms | wall s | ws MiB | xpu-smi peak MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| 884 | 5f 512×768 text100 | 512 | 257.7 (nl2) | 2.8 | 149.4 | 59.8 | 2.6 | 0.26 | 121.0 | — |
| 4,838 | 39f 512×768 text100 | 8192 | 1,831.8 | 465.3 | 526.2 | 503.9 | 12.6 | 1.84 | 996.0 | — |
| 22,726 | 124f 768×768 text1000 | 4096 | 12,263.5 | 6,523.4 | 2,190.9 | 2,120.2 | 49.0 | 12.31 | 1,551.9 | — |
| 38,710 | **1344×768 124f** text1000 | 4096 | 27,386.4 | 17,816.8 | 3,646.1 | 3,513.4 | 82.1 | 27.47 | 2,157.5 | **22,878** |
| 38,710 | 1344×768 124f（vscale 2^-12） | 4096 | 27,496.8 | 17,887.3 | 3,666.0 | 3,521.9 | 82.8 | 27.58 | 2,157.5 | — |
| 38,710 | 1344×768 124f | 8192 | 27,006.5 | 17,503.9 | 3,634.4 | 3,510.2 | 83.7 | 27.09 | 2,843.5 | **23,378** |
| 149,184 | 1344×768 124f + text 111,474（合成） | 2048 | 293,944.0 | 256,360.1 | 13,553.6 | 14,454.2 | 96.0 | **294.04** | 6,009.1 | **26,745** |
| 149,184 | 同上（vscale 0.125，默認） | 2048 | 294,653.8 | 256,985.7 | 13,573.6 | 14,496.1 | 91.9 | 294.75 | 6,009.1 | — |

- dense 對照：S=4,838 50 層 f16 = **1,407.1 ms** + 12.8 ms（chunked 1,832 ms = 1.30×；多一次 KV pass）。S=884 nl2 dense 127.8 ms vs chunk 262 ms（2.0×；細 S 時 KV pass 開銷主導）。S=38,710 dense 未跑（估算 p7 scratch 2.2 GB + ws ~6.1 GiB → 總 ~28.4 GiB，貼近上限且慢；唔冒險）。
- **1344×768 124f is 真 S=38,710** → **27.1–27.5 s/step**；8 steps ≈ 216 s（+ VAE decode 7.7 s + audio 1.6 s + TE ≈ 31 s → 全流程 ~4.3 分鐘，唔含 VAE load/TE init）；20 steps ≈ 550 s。
- **S=149,184 合像** → **294 s/step**；8 steps ≈ 39 分鐘；20 steps ≈ 98 分鐘（DiT only）→ 太慢，唔現實；bottleneck = f16 sidecar dense attention 256 s（87%）+ KV 14 s + MLP 14.5 s。
- per-layer：S=38,710 attn ~0.356 s/次（dense 56 heads × S² × D×4/f = 4.29e13 FLOP → ~120 TOPS）；S=149,184 attn 5.13 s/層（FLOPs 6.38e14 → ~124 TOPS）→ sidecar 固定在 ~120 TOPS 級（FP16 DPAS）；MLP+prologue ~0.29 s/層（38.7k）→ 1.0 s/層（149k）。
- x=開機狀態：每次 run 後 xpu-smi 返 228 MiB idle、冇 zombie、冇 Oops（見 §5）。

### 4.2 換算與 bottleneck
- 1344×768 124f（真 S）：50 層 27 s/step；attn 17.8 s = **65%**、kv（多算一次 prologue+qkv+rope 1/3 浪費）3.6 s = 13%、mlp 3.5 s = 13%、其餘 2.5 s（prologue+wo GEMM 等）。→ 想更快：取代 sidecar（更快 f16 kernel）或 Spark（只算 selected blocks；§6）或 context window。
- 149k：attn 87%。dense FLOPs 6.4e14/layer → 50 層 3.2e16 FLOP → 唔用 sparse 嘅話即使 120 TOPS 亦要 266 s。→ **需要 Spark/稀疏**（或 context window / two-pass low-res→upscaler）先行有機會到 8-20 steps 合理時間。
- 8 steps 全流程（真 1344×768 124f）估：DiT 50 層 × 8 = 216 s + final/embed 細 + VAE decode 7.7 s + audio 1.6 s + TE 31 s ≈ **4.3 分鐘**（同 xuan 的 464 s 8 steps ComfyUI 同一量級；xuan SGLang TP2 329 s）。20 steps ≈ 550 s（+TE/VAE ≈ 9.5 分鐘）——同 xuan 20-step TP2 670 s 同級。
- 若坚持「S=149k」級：294 s/step → 8 steps 39 分鐘 → 唔 acceptable → 下一步必須 Spark（phase-4 設計；預估 5× attention 減量 → ~70 s/step）或 context window / two-pass。

---

## 5. Crash 事故與 root cause（重要；全部已修）

### 5.1 現象
4 次 B70 事故（13:45:17、13:48:35、14:05:31、14:07:59；14:26:44）：
- 一個 python process 變 **Zl**（defunct，PPID 1，kill -9 無效，卡在 kernel exit path）；xpu-smi：GPU util 100% 或 0%（最後）、Memory Used 由 zombie 的 20.8 GiB / 2.9 GiB 佔住；SSH、host 正常；owner 容器健康。需協調者 SSH/WOL reboot（我冇執行 reboot）。
- dmesg 同一簽名：`Oops: general protection fault` in `__raw_spin_lock_irqsave` ← `complete_all` ← `drm_pagemap_zdd_destroy [drm_gpusvm_helper]` ← `drm_pagemap_folio_free` ← `free_zone_device_folio` ← `__migrate_device_finalize` ← `migrate_vma_finalize` ← `__drm_pagemap_migrate_to_ram` ← `drm_pagemap_migrate_to_ram` ← `do_swap_page` ← … ← `do_user_addr_fault`；user RIP 在 libc（Py_DECREF / dict lookup），CR2 = Python heap 位址；「python[…] exited with irqs disabled / preempt_count 1」。
- 語意：一個 Python heap 的 page 變成 **device-private**（被 GPU migrate 去 VRAM 的 pagemap PTE）→ 之後 CPU/Python touch 到 → `do_swap_page` → `drm_pagemap_migrate_to_ram` → GPF。

### 5.2 Root cause（我們自己的 bug）
`p10_final_layer` 的 `proc` lambda 內 gather kernel（id 9835）用咗 `const int32_t* lptr = list.data() + base;` —— `list` 係 host `std::vector<int32_t>`（video/audio row 清單）→ **GPU kernel 讀 host heap 位址** → xe GPU fault → driver 將該 host page migrate 到 VRAM（device-private）→ 之後 Python touch 到個 page → Oops。我雖然已經 `dmalloc+h2d` 咗 `dvr`/`dar` device copy，但 kernel 用錯咗 host pointer。
- 呢個解釋所有 observation：KV-only / attn-only stop 冇事（未行到 final layer）；dense p6 冇事（`run_final_layer` 用 device copy `dv_rows`/`da_rows`）；crash 在 p10_forward 之後的 Python 層（print 附近）；S=884 nl=2 首次約 40 s 後（JIT compile 完各 kernel）；之前 32,400 MiB 係第一個 crash 的 zombie 佔住 + 第二個 process 爭 memory。
- **修**：kernel 用 `dlist + base`（device call）；`p10_final_layer` 的 video/audio row-list 用 `dvr`/`dar`（h2d 經 pinned staging）。
- 其他 review 修到的事：**ws alloc byte/element 混淆**：`dmalloc<T>(q, A(bytes))` 把 byte 傳成 element count → bf16/f16 buffer 2×、f32 buffer 4×（S=884/R=512: 實測 225 MiB vs 原意 121 MiB；S=149k 會 ~14 GiB vs 7 GiB）→ 改 byte-based `da<T>(bytes/sizeof(T))`。**防禦**：p10_upload / final-layer row-list h2d 全部經 `sycl::malloc_host` pinned staging（唔再直接 `q.memcpy(dev, pageable_heap_ptr)`）；`p10_open` 同一 process 只開一個 handle（重複 call 返同一個；sidecar load fail 時 `p6_close`）；ws alloc 失敗釋放已 alloc 的緩衝；`P10_STOP_AFTER=kv|attn` bisect。
- 事故後大半日全部測試（dense control、chunk KV/attn stop、full forward、S=4838/22726/38710/149184）都 **exit 0、GPU 回 idle 228 MiB、冇 zombie、冇 Oops**（每次 run 前後 xpu-smi 檢查）。

### 5.3 Numerical 事故（唔會 crash）：S=149k fp16 overflow
- 默認 `P10_VSCALE=0.125`（p7 bridge 在 S=4.7k 用值）：S=149,184 50 層後 video output 有 NaN/inf。Layer scan（`d149_chain`）：L0 finite（absmax 14,656）、L25 finite（84,480）、**L35 inf 8,052,628 + NaN 5,996 rows**（absmax finite 872,448）、之後維持 bad → 即係 late-layer outlier rows 在 S=149k 放大了 V/hide（xuan 的 outlier amplification） → f16 accumulator/FP16 input overflow。
- 改 **`P10_VSCALE=2^-12`**（0.000244140625，outscale 4096；power-of-two → 無損）→ 全層有限（absmax 2.23/1.89，rms 0.387/0.240），時間一樣（294.0 s）。S=38,710 用 0.125（默認）亦 fine（finite）。S=4,838 對照 bit-exact 上述亦用 2^-12 測過。
- 建議：S ≥ 96k 用 `P10_VSCALE=2^-12`（保守）；若要統一，全部用 2^-12 亦 bit-exact parity（測試過）。註：scale 太細會令 f16 accumulator 值變細（仍 normal）；亦要留意 subnormal/精度，實測 fine。

---

## 6. Spark / 稀疏 attention 的評估（未 port kernel；設計 + 品質參考 + 預估）

### 6.1 xuan-Spark/Sol 語意（phase-4 已對；這裡只是為了本次評估重述）
- block 64（kAttnBc）；`s_blk[h,qb,kb] = (q_blk_mean[h,qb]·(k_blk_mean[h,kb]−k_mean))·scale·log2e`（ordered-fp16 存）。
- exact blocks：diag `|kb−qb| ≤ 1` ∪ sink `[sink0,sink1)` ∪ top-k（`k_select = min(rint(topk_ratio·(NK−n_sink)), n_non_sink)`；`k_select ≥ n_non_sink` 時全部 exact）。
- 未選中（tail）：`w = exp2(u−m_tail)`、`l_tail = Σ len_i·w_i`、`o_tail = Σ w_i·v_blk_sum_i`（pooled block V 和）。
- main：只算 exact blocks 的 KV 做 dense attention + online-softmax merge tail（`m=max(m_main,m_tail)`，`o=(o·e^{m−m2}+o_tail·e^{m_tail−m2})/l`）。
- qchunk 版：`qb_diag_offset` 讓 diagonal 用全域 qb；`nk > kMaxSparkBlocks` fallback dense。
- 官方 Spark-H3 = **Reblock + Reweight**（landmark-tree 重排、anchor 摘要 K/V + log-mass bias），xuan 的係簡化 Sol 變體（固定 block）；ComfyUI 0.48 有 spark-attn；XPU 冇現成 kernel（phase-4 已記錄；triton-xpu 3.7.0 在 B70 缺 `Python.h` + level_zero headers → 未用）。

### 6.2 我們的 torch 參考原型（xpu/phase10/spark_ref.py）
在真實 layer-0 q/k/v（S=884，H=56，D=128，from `ds0/xp_qkv_rope.bf16`；q absmax 12.2、k 12.3、v 29.9）與合成 N(0,1)（S=1024）：

| topk_ratio | 真實 layer0 qkv S=884：relL2 / cos | 合成 S=1024 relL2 |
|---|---|---|
| 1.0 | **3.15e-7 / 1.000000**（≈ dense ✓，exact-only） | 4.09e-7 |
| 0.5 | 8.91e-2 / 0.996480 | 4.82e-1 |
| 0.2 | **2.168e-1 / 0.976659** | 6.55e-1 |
| 0.1 | 2.489e-1 / 0.969207 | 6.83e-1 |

→ 在真實 qkv 上，xuan-Sol 近似在 20% topk 有 ~22% relL2 的 attention 誤差（cos 0.977）→ 端到端品質要靠 PSNR/視覺衡量（xuan 自己用 spark_topk=0.20 + dense warmup、官方 Spark-H3 宣稱 24.81 dB PSNR @10%）；**xuan-Sol 不是免費午餐**；若要品質要先上 official Reblock/Reweight（工作量更大）。合成分數係 random 無結構，唔代表真實。
（exact fraction：20% topk + diag±1 + sink：S=149k → nk=2331 → k_select 466+3 → ~20% blocks → attention FLOPs ~5× 少 → 256 s → ~51 s + proxy/select/tail 開銷（小，可忽略到 <1 s 級）；S=38.7k → nk=605 → ~20% 亦一樣；但 FLOPs 係 dense 的 20% → 17.8 s → ~3.6 s/step + 其餘 → 50 層 ~11 s/step → 8 steps ~88 s。）

### 6.3 XPU 可行性與工作量（建議方案，未實作）
1. Preprocess：由 packed qkv 做 `q_blk_mean [H,NQ,128] f32`、`k_blk_mean`（每 64 塊平均）、`v_blk_sum [H,NK,128] f32`（每 64 塊 V 和）、`k_mean`。SYCL kernel，每 (h,block) 一個 WG 128 threads；讀 qkv [S,3·inner] bf16、cross-block reduction — 簡單、過 98304 work-items 上限要 wave 切分。
2. Proxy scores：`S_blk[H,NQ,NK]` f32（或 ordered-fp16 u16） = qm@kmcᵀ·scale·log2e — NQ,NK 都 S/64（149k → 2331²）→ 用 joint_matrix/oneDNN bf16 GEMM 或 scalar（NQ*NK*128*H flops = 2331²*128*56 = 3.9e10 → 1 ms 級）。
3. Select + tail：每 (h,qb) 的 top-k 門檻（histogram/radix；XPU 冇 AMD ballot 但可用 work-group 內置；或用 per-row sort/selection 對 NK=2331 做 shared-memory radix）＋ diag ±1 + sink mask → `exact_idx`（uint16，NK ≤ 65535）→ tail 的 `m_tail/l_tail/o_tail`（per (h,qb) 128 維；w=exp2(u−m_tail)；`Σ w·v_blk_sum`）。~150 行。
4. Main：dense attention kernel（我們已有 sidecar 嘅 f16 版本，但它是預編譯、唔接受 block list）→ 需要自寫 SYCL attention kernel 支援「iterate selected blocks only + tail merge」（或改 f16 sidecar 不可能）→ **要新寫**（~300–500 行 SYCL，重用 phase-4 的 v1 kernel 但用 selected-block list 並 merge tail）→ 工作量 ~1–2 日 + 調試，且會似 v1 慢（phase-4 v1 0.57 TOPS → 對 S=149k 更慢）。或者把 selected blocks 的 K/V 包成 compact 陣列再呼叫 sidecar（q_len=rows, kv_len=n_exact*64）→ **但 softmax 的 normalization 要同 tail 合併，且每 q-block 的 selected set 唔同 → 每個 qb 要分開呼叫 sidecar，呼叫次數 NQ×H = 129,000 次（S=149k） — overhead 大**。所以需要真正的 Spark kernel。
5. 預估加速（如果 kernel 效率如 dense）：attention ×0.2 → 256 s → 51 s（+少量 overhead）；S=38.7k → 17.8 → ~4 s/step → 全 50 層 ~11 s/step → 8 steps ~88 s（+VAE/TE）。**但** xuan-Sol 品質代價（§6.2）要評估/接受。
6. 風險：accuracy（relL2 0.22 @20%）、jagged blocks workload 不均、`NK ≤ 65535` 上限（S ≤ 4.2M，OK）、work-items 上限、memory（exact_idx 2331²×56×2 B = 610 MB? S=149k: H*NQ*NK = 56×2331×2331 = 304M ×2B = 608 MB — fine；tail o 56*2331*128*4 = 67 MB；v_blk_sum 同理）。
7. 由於時間/風險（B70 crash 事故）**本次未 port kernel**；`spark_ref.py` 只作 quality reference。保留 dense 路徑 fallback。

---

## 7. 限制與下一步

1. **真正 1344×768 124f = S 38,710**（非 149,184）。該 case 已可行：50 層 27 s/step、峰值 23.4 GiB（chunk 8192）/22.9 GiB（chunk 4096）。8 steps 全流程估 ~4.3 min（含 TE 31 s、VAE decode 9 s）— 同 xuan 同級；20 steps ~9.5 min。**下一步**：用真的 `p9_run.py` 流程（TE + embed + VAE decode）跑一個 1344×768 124f 的 euler4/res8 樣本（需時，未做）；或在 `p9_run.py` 加 `--dit-lib libp10dit.so` 對應（p10_* ABI 一樣；只需選 lib 及 chunk；`p10_embed_batch` 直接 call p6 的 embed）。
2. **S=149,184 合像**：唔 OOM（26.1 GiB peak）、有限（要 `P10_VSCALE=2^-12`）、294 s/step（attn 87%）→ 8 steps 39 min、20 steps 98 min → **太大**。下一步選項：(a) **Spark/Sol kernel**（§6；估 attention ×0.2 → ~70 s/step；quality 待評估）；(b) **context window**（text/ref rows 唔重算 dense：xuan 的 `reuse_kv` 係 S≤96k 才有；149k 級要 prefix-only KV cache 才減到 ~25% FLOPs）；(c) **two-pass low-res→upscaler**（xuan 的 1088p two-pass：先用 960×544 等低解析度生成，再 3D latent upscaler 2×→1088p；但 149k 級的 1088p 兩段式本身都係 S=147,740 的 pass2）；(d) 接受 294 s/step（8 steps 39 min）。
3. **fp16 attention 的範圍**：S>96k 或 late-layer outlier 放大 → 需 `P10_VSCALE=2^-12`（2^-3 唔夠）；`sdp_fp16_fast`（無 clamp）未在 S=149k 試（默認用 `sdp_fp16`）。更長 S（>150k）要再降 vscale（2^-13…）或 Q/K 亦要 prescale（sidecar 的 QK 用 fp16 input；normalized q/k 沒 overflow，但 logits 大要留意）。建議默認把 p10 的 vscale 設 2^-12 for S ≥ 96k（env 可調）。
4. **KV pass 浪費**：p10 的 KV pass 會計埋 Q 部分的 qkv GEMM（1/3 浪費），係 S 細時 chunked 比 dense 慢 30% 的原因；如果將 KV pass 只做 K/V 行（需要 partial qkv GEMM：K/V 是 cols [inner:3inner] → 可以拆 2/3 GEMM）→ 可省 ~15% 時間。未做。
5. **Chunked 的 threshold**：S ≤ ~5k 用 dense（p6）更快；S > ~20k 用 p10（chunked）。我們未在 p10_run 加自動 sel；phase-5 的 `P5_ATTN=f16` + p6 dense 對 S≤21,504 仍然 OK（23,986 MiB）。建議：S > 30k → p10 chunked；否則 p6 dense。
6. **沒有與 ComfyUI gold 的端到端對照**（本階段只做 parity vs our dense + 時間/VRAM/有限性）；p10 的輸出與 p6 f16 完全相同（bit-exact）→ p6/p7/p8/p9 已驗的品質結論可沿用。
7. **p10_open 的 handle 規則**：單 process 單 handle；p10 的 `p10_embed_batch`/`p10_text_rope` 係 forward 去 p6_embed/rope（同一個 handle）→ 若要用 p10 做完整 pipeline（TE/embed/VAE），可以沿用 p9_run 邏輯，只需換 lib + chunk。`p10_open` 若再 call 會返同一個 handle（唔會開第二個）。
8. **Spark**：只做 torch 參考；XPU kernel 未 port；`spark_ref.py` 只做 quality；如要 Spark 見 §6.3 設計。
9. B70 狀態：多次 reboot 由協調者 SSH/WOL 執行；之後所有測試均 idle。最後一次運行後 GPU 228 MiB idle、冇 zombie、owner 容器健康、冇殘留 process；B70 保持開機。`/tmp/xuan-xpu-p10/` 留有 build/src/logs（B70 上；下次 reboot 清）。工作樹 `xpu/phase10/*`、`samples/p10_longseq/*`、`XPU_PORT_PHASE10.md`（未 commit）。

---

## 8. 產物、指令與授權標示

- 工作樹新增：`xpu/phase10/p10_long_dit.cpp`、`p10_build.py`、`make_inputs.py`、`p10_run.py`、`spark_ref.py`、`spark_ref_real.py`、`build_p10.sh`、`runmon.sh`；`samples/p10_longseq/`（logs、parity.json、spark_ref.json、README.md）；本檔 `XPU_PORT_PHASE10.md`。**冇改** phase 1–9 任何檔。
- B70 `/tmp/xuan-xpu-p10` 跑完已清（4.2 GB 的 dump/inputs/outputs/logs；最後狀態：GPU 228 MiB idle、0 zombie、0 Oops、6 個 owner 容器 Up）。工作樹的 `xpu/phase10/*` + `samples/p10_longseq/` 保留全部可重現內容。
- **授權標示**：`xpu/phase10/*.cpp|py` 原創 Apache-2.0（xuan-xpu-port）；語意參考 xuan（Apache-2.0：`h3_block.cpp` `forward_body_chunked`、`h3_modules.cpp` chunked FinalLayer、`attn_dense_wmma.hip` 的 workspace/qchunk、`attn_spark_wmma.hip` 的 Spark/Sol 語意）只作事實介面/數學契約；omni `lgrf_sdp` sidecar（owner venv，Apache-2.0 預編譯）以 `dlopen` runtime 呼叫（`sdp_fp16`，未複製未 re-license）；ComfyUI vendor 只讀語意（`patchify_video`、`_av_latent`、`PackedLayout`）。
- **重現指令（B70，`/tmp/xuan-xpu-p10`）**：
```
# (1) 準備 site：把工作樹 xpu/src、xpu/phase6/{p6_dit.cpp,p6_layout.py}、xpu/phase10/* 放到
#     /tmp/xuan-xpu-p10/site/{src,phase6,phase10}; P10_SITE=/tmp/xuan-xpu-p10/site python3 site/phase10/p10_build.py /tmp/xuan-xpu-p10
# (2) build（icpx -fsycl，一次）：
cp xpu/phase10/build_p10.sh xpu/phase10/runmon.sh /tmp/xuan-xpu-p10/
cd /tmp/xuan-xpu-p10 && bash build_p10.sh    # → build/libp10dit.so + build/libp6dit.so
# (3) inputs（owner venv CPU）：
PY=/home/imbelliz/h3-intel/.venv-xpu/bin/python
$PY make_inputs.py inp_124f 124 1344 768 1000 1234      # S=38,710 (真 1344×768 124f)
$PY make_inputs.py inp_149k 124 1344 768 111474 1234    # S=149,184 (合像 S>96k)
$PY make_inputs.py inp_small 5 512 768 100 1234         # S=884
$PY make_inputs.py inp_39f 39 512 768 100 1234          # S=4,838
# (4) parity（分 process；dense 必須 P5_ATTN=f16）：
$PY p10_run.py dense inp_small out_d 2            # with P5_ATTN=f16
$PY p10_run.py chunk inp_small out_c 2 512
#    → cmp_f32.py out_d/video.f32 out_c/video.f32  → relL2 0.0 neq 0
# (5) 長序列 timing / VRAM（每個 run 後 xpu-smi stats -d 0；runmon.sh 係 monitor  wrapper）：
./runmon.sh mon_38710.log $PY p10_run.py chunk inp_124f out_124f 50 8192
P10_VSCALE=0.000244140625 ./runmon.sh mon_149k.log $PY p10_run.py chunk inp_149k out_149k 50 2048
# (6) Spark 品質參考（CPU torch，唔用 GPU）：
$PY spark_ref.py ; $PY spark_ref_real.py ds0/xp_qkv_rope.bf16
```
- 測試後：B70 `/tmp/xuan-xpu-p10` 已 deleted；最後一次 run 後 xpu-smi GPU 228 MiB idle、冇 zombie、冇 Oops、owner 容器健康。

---

## 9. 附：事故時間線（全部已修，僅記錄）
- 13:45:17 Oops #1（第一次 chunked，sidecar `normAlpha=nullptr` 引發 SYCL error 68 → 之後 exit path Oops；zombie 177,425 佔 20.8 GiB）→ 協調者 reboot。
- 13:48:35 Oops #2（修正 alpha 後 nl=50 再次；zombie 180,041）→ 協調者 reboot。
- 14:05:31 Oops #3（reboot 後、修好 ws 之前：first chunk run S=884 nl=50）→ 協調者 reboot。
- 14:07:59 Oops #4（nl=2，S=884）→ 協調者 reboot。
- 14:26:44 Oops #5（reboot 後 14:25：KV-only stop OK、attn-only stop OK、full forward → Oops；zombie 5609 佔 2.9 GiB）→ 用 bisect 定位 final layer gather kernel 的 host pointer → 修 → 協調者 reboot（WOL）。
- 14:38 reboot 後（乾淨）：dense control、chunk nl=2、S=4838/22726/38710/149184 全部成功，冇 zombie、冇 Oops；GPU 228 MiB idle。
- 再一次：S=149k 默認 vscale 0.125 → NaN（非 crash）→ 2^-12 → finite。
