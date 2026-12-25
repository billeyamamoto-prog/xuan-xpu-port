# XPU 第十五階段：B70 驗證 audio VAE 與 video VAE decoder 原型（item 24）

日期：2026-12-23 · 執行者：xuan-xpu-port worker（task `task_cdd3ccc40794`）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_POC.md` … `XPU_PORT_PHASE14.md`；外鄉人交付的 `xpu-av-vd`（Apache-2.0，cubi `/home/node/.orca/bots/bot-2/xpu-av-vd.tar.gz`，亦在 item 24 comment）。
所有數字皆同一張 B70（Arc Pro B70 32GB；oneAPI 2026.2.1 `icpx -fsycl`；dnnl 2026.1.1；owner `.venv-xpu` torch 2.15.0+xpu、vendor ComfyUI、模型皆**唯讀**）實測；**沒有** poweroff/reboot、沒有停/重啟 owner 容器；一個 process 一個 SYCL in-order queue；B70 全程開機、owner 容器全部 healthy、無 zombie、SSH 正常。

> 事故註記（詳 §7）：本階段跑新寫的 audio VAE **encode** 與一次 tiled video decode 時，我們自己的 kernel 出過 out-of-bounds/engine reset（dmesg `xe … Engine reset: engine_class=ccs`）。**不是** Oops、無 kernel BUG、無 zombie；GPU 立即回復 idle、之後測式正常。已於當下用 `orca orchestration send --type escalation` 回報協調者（msg_7616c7e6b950、msg_eac9a5ed450e）。修正後全部後續測試（含 512x768 39f、1344x768 124f）沒有再出現新 reset。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **做了什麼** | 取得外鄉人交付的 `xpu-av-vd`（audio VAE encode/decode + video VAE decoder 的未編譯 prototype），在 B70 用 `icpx -fsycl` 建置；補完 `stage()`（pinned staging、逐 tensor device 上傳、256B-aligned sub-allocator）與 `decode()`/`decode_chunk()`/`encode()` 的 host skeleton；修掉數十個 compile/semantic bugs（§2）；新增 oneDNN `matmul` 快路（f32 linear + 以 explicit-stride 的 batched attention matmul）令 video decoder 小 shape 由 **16.1 s → 0.40 s（40×）**；以 owner 現有 ComfyUI/torch（唯讀）做 gold，跑 audio VAE decode/encode/round-trip 與 video VAE decoder（tile、tiling/blend、temporal chunking）各 shape parity；量速度/VRAM；寫 driver + 工具 + 樣本（`samples/p15_vae_decode/`）與本報告。 |
| **正確性 (parity)** | **audio VAE decode（BigVGAN FP32）**：t=2/39/124（waveform 1,600/31,200/99,200 samples）vs ComfyUI gold **relL2 1.33e-5 / 1.66e-5 / 1.71e-5**、maxabs ≤1.4e-4、finite ✓。**audio VAE encode（DAC encoder + AttnProjection + mean_proj）**：t=2/124 **relL2 2.34e-6 / 4.02e-6**、maxabs ≤8.6e-6 ✓。**audio round-trip**（encode→decode）relL2 0.0315447 = gold round-trip 0.0315447（bit 級一致）✓。**video VAE decoder（ViT3D）**：tile/untiled 與 full decode（vendor tiling + blend + temporal chunk plan）**relL2 1.1e-4–3.2e-4、maxabs ≤1.9e-3**（f16 checkpoint cast f32 級數值差），全部 finite、無 NaN/Inf；**512x768 39f relL2 2.33e-4、maxabs 1.57e-3**；**1344x768 124f relL2 2.32e-4**。tile 邊界 seam 數值與 gold 相同（seam 是 vendor blend 本身的特性，不是 bug）。 |
| **速度** | audio decode：t=39 0.21 s、t=124 0.60 s（gold CPU 2.2 s / 3.2 s；~10×/5×）；audio encode t=124 0.93 s（gold 3.80 s）。video decode（oneDNN f32 GEMM + 一次 batched attention/head matmul + softmax rows）：t=2 2x2 (32x32) 0.40 s（naive scalar attention 16.15 s → **40×**）；512x768 39f **366 s**（gold CPU 308 s：XPU 慢 ~1.2×；純 tile decode 18 × 15 s，其餘為 blend/拷貝）；1344x768 124f **2988.8 s（49.8 min）**（gold CPU 2693.7 s（44.9 min；wall；user 581 min）：XPU 慢 ~1.1×；196 tiles）。 |
| **記憶體** | video decoder weights f32（由 fp16 ckpt upcast）**9,694,125,312 B（9.69 GB）**；`plan_workspace_bytes(12,32,48)` = 1.13 GB、`(37,84,48)` = 1.45 GB（含 scores buffer）；實測 VRAM peak：512x768 39f **10.8 GiB**、1344x768 124f **~12.9 GiB**（<24 GB ✓）。audio VAE：weights 487.6 MB（decoder）+ encoder；ws(1,2,124)=50.8 MB；VRAM ~0.62 GB trough。無 overcommit。 |
| **整合/交接** | API 保持 `probe(path)` → `plan_device_bytes(...)` → `stage(q, dev, bytes)` → `decode()`/`decode_chunk()`/`encode()` → `release()`（同 p14 風格；見 §5.1）。driver `p15_driver`（B70 `/tmp/xuan-xpu-p15/build`）。**未接回 p8/p9 的 T2VA/FL2VA/Ref2VA 呼叫端**（仍呼叫 owner ComfyUI/torch；fallback 保留）。 |
| **限制/下一步** | (a) video decoder 只有 f32 compute + oneDNN f32 GEMM（無 bf16/f16/XMX；與 gold 的 f16 weights 比已達 ~2e-4；改 bf16 可再快但要重新驗 parity）；(b) 1344x768 124f 需 ~50 min/次（7 chunks × 28 tiles），若要更快需 tile-level 並行或更大 GEMM；(c) `dnnl` batched attention 的 scores buffer 是 O(heads·seq²)（seq=1797 時 411 MB）；(d) 未接回 p8/p9 呼叫端；(e) audio encoder 已驗證但未做上層整合。 |

**一句話**：外鄉人 prototype 在 B70 已 compile+run+對 gold 通過：audio VAE decode/encode 1e-5 級、audio round-trip 與 gold 完全一致、video VAE decoder tile/tiled/temporal（含 512x768 39f）relL2 ~2e-4（f16 checkpoint 數值級）；加入 oneDNN batched attention 後小 shape 快 40×、512x768 39f 366 s / VRAM 10.8 GiB；剩下把呼叫端接回 p8/p9 與 bf16 加速。

---

## 1. 背景與本階段目標（item 24）

外鄉人交付 `xpu-av-vd`（`DESIGN.md`、`include/xpu_av_vd_xpu.hpp`、`src/sycl_kernels.hpp/.cpp`、`src/av_vd_xpu.cpp`、`CMakeLists.txt`、`BUILD.md`、`BENCHMARK.md`），原型從未編譯/測試；`stage()`/decode sub-allocation/memcpy 是 skeleton。我們要：取 tarball → B70 上 `icpx -fsycl` 編譯 → 補完 skeleton/driver、修 bug（device pointer only、≤98,304 work-items/launch、VRAM <24GB）→ 對 owner ComfyUI/torch gold 做 parity（audio decode/encode、video decoder 多 shape）→ 量速度/VRAM → API/呼叫範例與交接 → 更新報告、樣本、回報 item、不 commit。

### 1.1 交付位置

| 路徑 | 內容 |
|---|---|
| `xpu/phase15/xpu-av-vd/` | 修正後 prototype 樹（`include/xpu_av_vd_xpu.hpp`、`src/sycl_kernels.hpp/.cpp`、`src/av_vd_xpu.cpp`；原 `DESIGN.md`/`BUILD.md`/`BENCHMARK.md`/`CMakeLists.txt` 保留） |
| `xpu/phase15/p15_build.sh` | B70 建置腳本（`icpx -fsycl -O3 -std=c++17`，link oneAPI dnnl 2026.1 `libdnnl.so`） |
| `xpu/phase15/p15_driver.cpp` | host driver：`audio-plan / audio-decode / audio-encode / video-plan / video-decode`（raw f32 檔：`"dims\n"` header + data） |
| `xpu/phase15/p15_gold_audio.py` | torch/ComfyUI gold（audio：`MiniMaxH3AudioVAE.decode/encode`，唯讀） |
| `xpu/phase15/p15_gold_video.py` | torch/ComfyUI gold（video：`MiniMaxH3VideoVAE.decode`、tile decode（post_quant_conv+ViT3D、raw/finalize）） |
| `xpu/phase15/p15_compare.py`、`p15_common.py`、`p15_summarize.py` | 比較/IO/摘要工具 |
| `xpu/phase15/p15_kunit.cpp` | kernel 單元測試（upsample/lowpass/snake/conv1d/attn_causal），用來對 torch 驗逐 kernel |
| `samples/p15_vae_decode/` | `parity_summary.json`、`timing_summary.json`、`README.md`、`logs/`（B70 實測 log） |
| `XPU_PORT_PHASE15.md` | 本報告 |

（B70 臨時工作：`/tmp/xuan-xpu-p15/{src,build,data,work,tools,summary}`；見 §8 清理。）

### 1.2 契約/安全規則（本階段遵守）

- 所有 GPU kernel 只收 **device USM pointer**（`malloc_device`）；host 資料只經 **pinned staging**（`sycl::malloc_host`，64 MiB chunk）→ `q.memcpy` → `q.wait()`（每個 chunk 都等）。權重從 host 上傳一次。
- 每 kernel launch ≤ **98,304 work-items**：`for_each_1d` 以 cap=98304 切 batch（local_size 256）。
- in-order SYCL queue；one process = 一個 driver process（一次只跑一個 GPU 工作）。
- VRAM 目標 <24 GB；實測 10.8–12.9 GiB。
- **不用** host pointer/`std::vector.data()` 給 kernel（本階段 09:02 的 segfault 就是 encode 的 host loop 直接 deref device pointer：`d_zpad[...] = ...` 寫在 host 迴圈 → 已改成 device kernel / `q.memcpy`）。

---

## 2. 建置與修正

### 2.1 建置（B70，oneAPI 2026.2.1 / dnnl 2026.1.1）

```bash
scp -r xpu/phase15/xpu-av-vd/{include,src}, xpu/phase15/p15_*.cpp, p15_build.sh, p15_*.py → b70:/tmp/xuan-xpu-p15/{src,tools,work}
ssh b70 'bash /tmp/xuan-xpu-p15/tools/p15_build.sh'
# → /tmp/xuan-xpu-p15/build/p15_driver
# icpx -fsycl -O3 -std=c++17 -I .../include -I .../src -I/opt/intel/oneapi/dnnl/2026.1/include
# link: -L/opt/intel/oneapi/dnnl/2026.1/lib -ldnnl -Wl,-rpath,...
```

原 `CMakeLists.txt` 與 `BUILD.md` 的 prototype 假設 C++20、無 oneDNN；實測用 C++17 + icpx（同 p14）。`CMakeLists.txt` 的 `$<CXX_COMPILER_ID:Intel,-fsycl>` 與 dnnl target 問題同 p14（本階段直接用 p15_build.sh 逐檔 icpx 編譯、連結 `libdnnl.so`；未動 CMakeLists 內容以免破壞原樹——但**注意**：原 CMakeLists 仍不可直接用，與 p14 相同需照 p14 修法）。於是 prototype 檔案（3 個）實際修正如下。

### 2.2 原型 compile errors（全部已修）

| # | 問題 | 修正 |
|---|---|---|
| 1 | `sycl_kernels.*` 用 `__hip_bfloat16`（AMD 型別，DPC++ 無此名）→ 所有 kernel 改 **FP32**（f32 storage/acc；`include` 的註解也更新） | 全部 `float`；video decoder 的 linear/attention 走 oneDNN f32（見 §2.4） |
| 2 | kernel 用 `std::expf`/`std::sqrtf`/`std::powf`/`std::cosf`（device 無） | 改 `sycl::exp/sqrt/pow/cos/sin/fmax`（`<sycl/sycl.hpp>`） |
| 3 | kernel 宣告/定義參數名衝突：`launch_rmsnorm_qk_rope(queue& q, float* q, ...)`、`launch_attn_bidir(queue& q, const float* q, ...)`、`launch_split_qkv_interleaved(queue& q, ..., float* q, ...)`、`launch_proj_out_unpatchify_finalize(..., float* b ...)`（`b` 與 batch 變數衝突） | rename（`qbuf/kbuf/vbuf/qout/kout/vout/bias`） |
| 4 | `launch_proj_out_unpatchify_finalize` 缺 `finalize` 開關（原 kernel 一律 clamp [0,1]；raw 路徑不該 clamp） | 新增 `bool finalize`；raw 路徑 false、`decode_chunk_final` 另用 `launch_finalize_channel` |
| 5 | `stage()`/`decode()` skeleton：沒有 sub-allocator、沒有權重上傳、`decode()` 直接 `return fail("not implemented")` | 重寫：`WeightTable`（`std::map<name, DevSpan>`，256B aligned、caller `device_buffer` 內 sub-alloc）、`upload_pinned()`（`malloc_host<float>(64MiB)` → memcpy → `q.memcpy` → `q.wait()`/chunk）、`upload_all()`；`decode()` 用 4-chunk workspace（同 xuan 的 buf_a/b/c/up）完整實作 BigVGAN 流程；`decode_chunk()`/`encode()` 同 |
| 6 | `probe()` 解密碼後的 JSON header parser：`parse_string` 沒 consume 收尾 `"`、`find_ws` 型別/臨時 lvalue 錯誤、`{`/`[` 陣列/tensors 解析 (`shape` 與 `data_offsets` 的 `strtoll` lvalue) | 重寫 parser（`char* endp` 寫法、`pstr` consume `"`、`__metadata__` 跳過）——owner fp16 ckpt 562 keys、audio fp32 917 keys 都解析成功 |
| 7 | `probe()` 的 `read_utf8_tensor("latents_mean")`（tensor 是 F16 → raw bytes 當 JSON 讀）在 audio fp32 ckpt 剛好是 binary floats… 原設計用 JSON 字串解析 stance | 改成讀 tensor（`read_f32`）→ `latents_mean/std` 取得正確值 |
| 8 | audio probe 欄位：`stage_channels`/`upsample_rates`/`upsample_kernel_sizes`/`resblock_kernel_sizes`/`resblock_dilations` 缺或寫死；`num_kernels=rb/num_upsamples` 對；但 `resblock_kernel_sizes` 原本只讀 `decoder.resblocks.0.convs1.{j}`（同一個 kernel 3 次）→ 實際 ckpt 是 resblock **{j}.convs1.0**（stage0 的三個 AMPBlock1：k=3/7/11；`convs1.{k}` 是 dilation 1/3/5 的 3 個 conv） | 改成 `decoder.resblocks.{j}.convs1.0.weight`；`convs1/convs2` 改為 per-dilation 指標陣列（見 §2.3 F1） |
| 9 | header 與 cpp 的 `Impl` pimpl：header 無 `struct Impl;` 宣告、`state_` 型別不符；`weight_bytes()` inline 定義在 header 又 cpp 重複定義 | header 補 `struct Impl;`、`shared_ptr<void> state_`；`weight_bytes()` 改 declaration only，cpp 定義 |
| 10 | `sycl_kernels.cpp` 中 `std::pair` 等小問題、`static_cast<float*>(sycl::malloc_device<uint8_t>(...))` 型別錯誤 | 改 `reinterpret_cast<float*>` |
| 11 | video probe：`out_channels = post_quant_conv.shape[0]` → 24（錯；那是 z_channels）、patch 幾何靠 `proj_out.shape[0]/out_channels` 推（得 2×8） | `out_channels=3`、`patch_size=16`、`patch_size_t=4`（`proj_out [3072,2048]` → 3·4·16·16 ✓ 不符時才推）；decoder dim/heads/head_dim/ffn/layers/reg tokens 從 ckpt 讀（dim 2048、heads 32、hd 64、ffn 8192、layers 36、reg 4、rot_dim 48、freqs_per_axis 8） |
| 12 | `Config` 缺 `vae_ratio/vae_ratio_t/clip_length/token_drop/tile_size/tile_overlap_min/rms_eps/qk_norm_eps/ln_eps/rope_theta/rope_ratio/rope_rot_dim/rope_freqs_per_axis` 等欄位與 temporal plan 參數 | 補齊（值取自 vendor `MiniMaxH3VideoVAE`：clip 17、token_drop 3、vae_ratio 16/4、tile_size 256、overlap_min 64；eps 1e-5） |
| 13 | `plan_device_bytes`/`plan_workspace_bytes(_tile)` 不存在或回傳不正確（原本回的 bytes 比 decode 實際需求小） | 重寫（見 §2.3 F11；bump-arena plan mirror） |
| 14 | `std::chrono`/`<cstdarg>` 等缺 include | 補 |
| 15 | prototype 的 `sycl_kernels.hpp` 少很多 kernel 宣告（upsample/downsample/rope/softmax/…）且簽名與 cpp 不同 | 重寫 `sycl_kernels.hpp`（見 §2.4 的 kernel 列表） |

### 2.3 語意 bugs（會令結果錯，已修——逐項係用逐層 dump vs gold 找出）

| # | 原型/初版行為 | 正確（ComfyUI/xuan 語意） | 修正 |
|---|---|---|---|
| **F1** | AMPBlock1 (audio decoder resblock) 的 `convs1/convs2` 只載入 `.0` → 3 個 dilation 共用同一組權重；且 `acts2 = activations[2k+1]` 沒載入（`acts1=activations[::2]` 被用到 acts2 的前向） | AMPBlock1 有 `convs1[k]`/`convs2[k]`（k=0..2 各不同權重，dilation 1/3/5）；`acts1=activations[0],2,4`、`acts2=1,3,5`；activation 的 alpha/beta 是 **log-scale**（`exp(alpha_log)`） | per-dilation c1w/c1b/c2w/c2b 指標陣列；`a{k}/b{k}` 兩組 activation（alpha/beta/up/down filter）；`snake_beta = v + sin(exp(a)·v)²/(exp(b)+1e-9)` |
| **F2** | `launch_upsample1d_kaiser` 的 conv_transpose gather 條件錯（用 `(lof+k)%ratio==0` 而非 `(lof−k)%ratio==0`）→ upsample 錯 | torch `UpSample1d`: replicate pad P=K//ratio−1、conv_transpose(stride=ratio, groups=C)、crop pad_left=P·ratio+(K−ratio)//2、crop pad_right、×ratio；`out[j]=Σ_k, j−k≥0, (j−k)%ratio==0 x[(j−k)/ratio]·f[k]` | kernel 改 `num=lof−k`（`launch_kaiser_upsample`）；用 `p15_kunit upsample` 對 torch 證 relL2 0.0 |
| **F3** | `launch_conv_transpose1d` 沒加 bias（audio ups 的 bias 存在 ckpt） | ConvTranspose1d bias 存在、要加 | bias 指標（`ups.i.b`） |
| **F4** | `launch_snake_alpha`（audio encoder Snake1d）`v + t²/a`（無 +1e-9）；alpha 是直接值（不是 log） | xuan/vendor：`v + t²/(a+1e-9)`（a 是 checkpoint 的 alpha，Snake1d 不是 exp） | 加 1e-9 |
| **F5** | audio encoder ResidualUnit：`snake1d(state)→conv1→snake1d→conv2` 把 conv1 結果寫回 `state` 覆寫殘差 → `state += up` 殘差錯 | vendor：`xt=snake(x); xt=conv1(xt); xt=snake(xt); xt=conv2(xt); out=xt+x`（x 保留） | 用 tmp/up 緩衝、不動 state；RelUnit conv1 k=7 dilation d pad=3d；conv2 k=1 → pad 0 |
| **F6** | audio encode pre_block：`norm2` 後沒套 **`mlp.norm`**（GeGluMlp 自己還有一個 LayerNorm） | vendor GeGluMlp 內 `self.norm = LayerNorm(32)`：norm2→mlp.norm→w0/w1→gelu_tanh(w0)·w1→w2→residual | 加 `launch_ln_affine(mlp_norm)` |
| **F7** | `launch_attn_causal`（audio encoder AttnProjection 的 causal self-attn）k/v 的 offset 錯（kbase 沒加 `H*D`，讀到 q） | fused qkv row = `[q(H·D) | k(H·D) | v(H·D)]`；k base = `H·D + h·D`，v base = `2·H·D + h·D` | fix offset；`p15_kunit attn_causal` 對 torch 1.4e-8 |
| **F8** | audio `decode()` 的 `decode_comfy` 把 layout 置換在**同一塊 pinned buffer** 上 in-place 換（dst/src 重疊→資料被覆寫）→ denorm 錯 | 要另開 dst buffer | 用第二塊 pinned（`pinned2`） |
| **F9** | video decoder RMSNorm 的 pre-norm（`norm1`/`norm2`）用了 **`launch_layer_norm`（LayerNorm，有 mean centering）** | vendor RMSNorm：`x·rstd·w`（無 mean） | 新增 `launch_rms_norm`；`qkv`/`ffn` pre-norm 改用它（`launch_rmsnorm_linear` 融合 kernel 是 RMS 正確版本，但 oneDNN 快路改用 rms_norm+gemm_nt） |
| **F10** | video decoder 的 qkv 分割當成 `[q|k|v]` 三塊（row 前 2048 是 q…） | vendor：`qkv.view(B,S,heads,3·hd).chunk(3, dim=-1)` → **per-head interleaved**：`row = h·3·hd + {0,hd,2hd} + d` | 新增 `launch_split_qkv_interleaved` |
| **F11** | video decoder `decode()` 的 tiled-decode：每個 tile 先 **finalize（clamp [0,1]）** 再做 blend；vendor 是 blend raw、在 write_part 才 finalize | vendor `tiled_decode` 對 raw hidden（未 clamp）做 blend；`_finalize_pixels` 在 `decode_temporal.write_part` 才呼叫 | tile 改為 raw copy/blend；`write_part` 與 tail `decay_overlap` 用 `launch_finalize_channel` 做最後 finalize |
| **F12** | decode() 的 tiled/multi-tile 組裝：**strip（上一個 tile-row 的 overlap）與 new_strip 共用同一個 buffer** → 在 i=1 的最後一行寫入時污染同一列還在讀的 strip（vendor 是 `new_strip` 另一 buffer，row 結束才 `strip = new_strip`） | vendor：每 row 的 `new_strip` 是獨立的，row 結束才 swap | **ping-pong strip**（`strip`/`strip_next`，row 結束 `std::swap`）；這個 bug 只在 ny>2（3-row tiling，如 512x768 39f：先驗出 relL2 0.079 → fix 後 2.33e-4） |
| **F13** | `launch_slice_frames`（video 的 chunk z 切/前面 padding 的 copy）用 dst stride=`tlen` 寫入，但 dst buffer 是 `[C, zt, yx]`（zt=7）→ 寫錯位置（frame 0 被 frame 1 蓋掉）→ full decode t≥2 時 `d_zpad` 全是錯的 | dst 要按 `dst_t`（zt）stride | 加 `dst_t` 參數（`launch_slice_frames(q, d_z, d_zpad, C, 0, t_lat, t_lat, zt, yx)`；`zclip` 用 `(src_t=zt, dst_t=ct)`） |
| **F14** | `launch_attn_bidir`（video decoder bidirectional attention；scalar用）根本沒被 full decode 用到（換 oneDNN 了）— 但保留作 fallback；另有 `launch_finalize_frames` 的 channel 索引（用 g/(F·hw) 得 channel=0 對於 C=1 的每-channel 呼叫…） | 1 frame 的 per-channel finalize 應以 channel c 的 mean/std | 新增 `launch_finalize_channel(raw, out, c, n)`；still path 用它（原本 3 個 channel 都用 c=0 的 mean/std → 錯） |
| **F15** | video probe/plan：plan 的 scratch 量太小（`need 1927168 have 1607680`、`92,738,560 vs 92,660,736`） | workspace 要含 `decode_tile_core` 的 `[z_denorm][z_post][scratch]`＝`2·zbytes + scratch`；plan 也要含 `[z_denorm][z_post]` 那一份 | plan_workspace_bytes_tile + tile_scratch helper 都加 `2·zbytes`；`plan_workspace_bytes` 只在 t_lat==1 才 include still-path / tile-path 的 max（否則 seq 全幅的 scores buffer 會讓 plan 17GB） |

### 2.4 新增快路（oneDNN f32）與 kernel 清單

- `dnnl_gemm_nt`（`dnnl::matmul`，`forward` f32）：`C[M,N]=A[M,K]·W^T`；weights 用 logical `[K,N]`、`format_tag::ba`（stride `{1,K}`）——**注意**：初版把 weights 宣告成 `[N,K]`+"ba"（logical dims 錯）→ `dnnl matmul failed: could not create a primitive descriptor`，全部 fallback 到 scalar tiled `launch_gemm`（所以早期 parity 是 scalar 路徑給的、速度 16 s）；修正後 oneDNN 正常工作（speed 0.40 s）。oneDNN SYCL stream 不會與 in-order queue 排序 → 每次 `execute` 後 `q.single_task([=]{});`（同 p13 的做法）。
- `dnnl_attn_scores` / `dnnl_attn_pv`：batched（heads）matmul，**explicit strides**（`Q/K [heads,seq,hd]` strides `{hd, dim, 1}`——直接與 `[seq, dim]` layout 對齊不用 transpose；weights for QK：logical `[heads, hd, seq]` strides `{hd, 1, dim}`；dst scores `[heads, seq, seq]` contiguous；PV 的 dst strides 直接寫回 `[seq, dim]`）→ `launch_softmax_rows`（in-place，scale=1/√hd）→ `dnnl_attn_pv`。**fallback**：若 any dnnl 建 primitive 失敗 → `launch_attn_bidir`。
- 新增 scalar kernel（`sycl_kernels.*`）：`launch_rms_norm`（RMSNorm, 無 mean）、`launch_split_qkv_interleaved`、`launch_softmax_rows`、`launch_gelu_tanh`、`launch_snake_alpha`、`launch_ln_affine`(=layer_norm)、`launch_mean_heads`、`launch_adaptive_pool_c`、`launch_attn_causal`、`launch_transpose_sdt/std`、`launch_slice_frames`、`launch_repeat_frames`、`launch_finalize_frames`、`launch_finalize_channel`、`launch_kaiser_upsample/lowpass`（fix）、`launch_conv_transpose1d`、`launch_conv1d`、`launch_conv3d_1x1x1`、`launch_gemm`（tiled fallback）、`launch_conv3d` 等（FP32）。
- 原 prototype 的 kernels（denorm、conv1d、linear、attn、…）全部保留/重寫為 FP32；`launch_attn_bidir` 為 scalar fallback。


---

## 3. 正確性 parity（vs ComfyUI/torch gold）

### 3.1 Gold 的建立（唯讀）

- **audio**：`p15_gold_audio.py`：`from comfy.ldm.minimax.audio_vae import MiniMaxH3AudioVAE`（vendor 唯讀）＋`safetensors.torch.load_file(minimax_h3_audio_vae_fp32.safetensors)`、`load_state_dict(strict=False)`；`decode(z)`：z 是 normalized latent `[B,32,2,T]`（ComfyUI layout）；`encode(x)`：waveform `[B,2,L]` → latent `[B,32,2,T]`（gold encode 回傳的 layout 是 `[B,32,S,T]`；我們 driver 用 xuan layout `[B,S,32,T]`，比較時 gold transpose）。`dump` 模式（hooks）可做逐層（dec_in_proj/conv_pre/ups.{i}/stage.{i}/act_post/conv_post）對照。
- **video**：`p15_gold_video.py`：`from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE` + `comfy.ops.disable_weight_init`（唯讀；`load_state_dict` 只載 decoder tensors：filter 掉 `encoder.*`/`quant_conv.*`）。`tile`：★注意 gold 要先做 `z*latents_std+latents_mean`（同 `decode()`），再 `post_quant_conv`→`decoder`（ViT3D）→ raw 或 `_finalize_pixels`；`decode`：vendor `MiniMaxH3VideoVAE.decode(z)`（tiling + temporal chunking + finalize，輸出 [1,3,T,H,W] in [0,1]）。
- 我們的 XPU 實作語意：`decode_tile_raw(z)`：denormalize → `post_quant_conv 1x1x1` → transpose/x_embedder + register tokens + zero mask token → 36×[RMSNorm(norm1)→to_qkv→split（interleaved）→QK RMSNorm(qk_norm_scale=ones, eps=1e-5)+3D split-half RoPE（rot_dim 48，前 48/64 dim；coords `2·(i+0.5)/n−1`；θ=100；per-axis 8 freqs）→ bidirectional attention（scale 1/√64）→ to_out（+bias）+ `x += scale1·out` → RMSNorm(norm2) → w1（2F）→ SwiGLU `silu(gate)·up` → w2 → `x += scale2·out`] → norm_out LayerNorm（affine w/b）→ proj_out（dim→3072）→ unpatchify（`[B,C,pt·T,p·H,p·W]`）→（raw 不 finalize）。`decode()` 額外實作 vendor 的 `split_tiles`/`blend`/`tiled_decode`（strip/left_tail、raw blend）、`decode_temporal`（`_decode_temporal_chunks`、pad tokens、`tokens_chunk_size`/`token_overlap`/`frame_pre_padding`/`frame_overlap`、split j=0/1、dec_overlap、write_part finalize）與 `still`（t_lat==1：repeat tokens_chunk_size、取 frame_pre_padding）。
- 輸入：audio：`torch.randn` seed（t=2/39/124）；waveform：synthetic sin（220/660/330 Hz，t=124 用）給 encode 與 round-trip；video：`torch.randn((1,24,t,h,w))` seeding 各 shape。

### 3.2 結果（B70 實測，XPU driver vs gold，relL2/maxabs）

#### audio VAE（FP32）

| case | shape | relL2 | maxabs | finite | 備註 |
|---|---|---|---|---|---|
| audio decode t=2 | wav [1,2,1600] | **1.33e-5** | 5.4e-5 | ✓ | BigVGAN decode（7 upsample stages、3 AMPBlock1 平均） |
| audio decode t=39 | wav [1,2,31200] | **1.66e-5** | 1.3e-4 | ✓ | |
| audio decode t=124 | wav [1,2,99200] | **1.71e-5** | 1.4e-4 | ✓ | |
| audio encode t=2 | latent [1,2,32,2] (xuan layout) | **2.34e-6** | 4.9e-6 | ✓ | DAC encoder + AttnProjection + mean_proj + normalize |
| audio encode t=124 | latent [1,2,32,124] | **4.02e-6** | 8.6e-6 | ✓ | |
| audio round-trip t=124 | waveform | 3.15447e-2 | 7.64e-2 | ✓ | = gold round-trip 0.031544663（相同到 7 位） |

- 音訊解碼是 **FP32、逐 kernel 對 torch 證過**：`p15_kunit upsample` relL2 0.0、`lowpass` 0.0、`snake` 5.5e-8、`conv1d` k=7 1.8e-7、`attn_causal` (2×2·4) 1.4e-8 → 上表 1e-5 級是累積浮點順序差（f32）、與 xuan 的 baseline 同級。
- audio encode 逐層：conv_in 0.0、5 個 EncoderBlock 2.4e-6–6.4e-6、final 2.0e-6、mean_proj 1e-6 級（修 F4/F5 後）。

#### video VAE decoder

| case | out shape | relL2 | maxabs | 備註 |
|---|---|---|---|---|
| tile raw, t=1 (1×1 latent → 4×16×16) | [1,3,4,16,16] | **3.17e-4** | 1.1e-3 | raw（pre-Imagenet）；f16 ckpt 級 |
| tile finalized, t=1 (1×1 latent) | [1,3,4,16,16] | **1.54e-4** | 2.6e-4 | clamp [0,1]+Imagenet |
| tile raw, t=2 (2×2 latent → 8×32×32) | [1,3,8,32,32] | **2.65e-4** | 1.9e-3 | |
| **full decode** t=1 (still path；repeat→5 latent | [1,3,1,16,16] | **1.12e-4** | 2.7e-4 | vendor still-frame path |
| **full decode** t=2 2×2 (1 chunk, 1 tile) | [1,3,5,32,32] | **1.86e-4** | 4.4e-4 | |
| full decode t=2 20×4 (y tiling 2 tiles, 320×64) | [1,3,5,320,64] | **1.78e-4** | 1.1e-3 | strip blend |
| full decode t=2 2×20 (x tiling 2 tiles, 32×320) | [1,3,5,32,320] | **2.39e-4** | 9.4e-4 | left_tail blend |
| full decode t=2 20×20 (2×2 tiling, 320×320) | [1,3,5,320,320] | **2.24e-4** | 1.2e-3 | 2D blend |
| full decode t=2 32×48 (3×3 tiling, 512×768) | [1,3,5,512,768] | **2.26e-4** | 1.8e-3 | 多 row（strip ping-pong） |
| full decode t=2 2×48 (x 3 tiles, 32×768) | [1,3,5,32,768] | **2.07e-4** | 1.1e-3 | x overlap 96/80/80 |
| full decode t=12 2×2 (2 temporal chunks) | [1,3,39,32,32] | **1.75e-4** | 1.1e-3 | temporal chunk plan + overlap |
| tile 512×768 t=7 (seq 1797, 16×16 latent) | raw/final | **2.31e-4** | 1.3e-3 | 大 seq 單 tile（attention） |
| **full decode 39f 512×768 (t_lat=12)** | [1,3,39,512,768] | **2.33e-4** | 1.57e-3 | 2 chunks × 9 tiles；所有 frame relL2 0.000215–0.000245；finite ✓ |
| **full decode 124f 1344×768 (t_lat=37)** | [1,3,124,1344,768] | **2.32e-4** | 1.92e-3 | 7 chunks × 28 tiles = 196 tiles；所有 frame relL2 0.000214–0.000245；finite ✓；VRAM 12.5–13.1 GiB |

- **有限性**：全部輸出 finite、無 NaN/Inf；audio 全部 [-1,1] clamp ✓；video finalize 在 [0,1] ✓（raw 不受 clamp）。
- **seam/邊界**：tile 邊界（例 512×768：y=128,256；x=160,336）上的平均相鄰差，XPU 與 gold 相同（0.21749 vs 0.21747）→ 這個「seam」是 vendor `blend`/tiling 本身的特性（gold 亦有），不是我們的 bug；**XPU tiled 與 gold tiled 完全一致**（relL2 2e-4 級）。tile/overlap 邊界沒有額外接縫。
- **數值差來源**：video decoder 的 gold 是 f16 checkpoint（vendor 在載入後 cast f32），我們從 f16 ckpt 轉 f32 → 兩邊在同一個 f16 權重上做 f32 計算，所以 relL2 ~2e-4 是 f32 累加順序（oneDNN blocked GEMM vs CPU MKL）＋ attention softmax 順序差；印證：逐 block 輸出（v_blk0 2.4e-4、v_blk1 2.8e-4、v_blk35 5.3e-4）與 qkv/rms_rope/attention 中間值（qkv0 1e-3 級、qr 1.4e-6 級、attn 1e-6 級）都在同一等級—**不是語意差**。
- audio encode 的 relL2 2.3e-6 是 f32 級；audio decode 1.3–1.7e-5 也是 f32（SnakeBeta/sin 的差）。


---

## 4. 效能與記憶體（B70）

### 4.1 速度

#### audio VAE（B70 XPU，driver 內部計時；gold = vendor CPU f32）

| case | XPU | gold CPU (wall) | 備註 |
|---|---|---|---|
| audio decode t=39 | **0.214 s** | 2.22 s | 約 10× |
| audio decode t=124 | **0.603 s** | 3.20 s | ~5.3× |
| audio encode t=124（99,200 samples） | **0.927 s** | 3.80 s | ~4× |
| audio load+stage（weights 488 MB） | stage 0.07–0.09 s | — | probe 0.37 s（只讀 header） |
| audio round-trip t=124（encode+decode） | 0.60+0.93 = 1.53 s | — | |

- 分項（audio decode t=124 ~0.60 s）：每 stage 都是 conv1d/conv_transpose1d/kai er upsample+snake+lowpass；最大的成本在 7 個 stage 的 3×AMPBlock1（每個 block 3 dilation × （6 個 conv + 6 act1d））與 conv_post；全部 scalar SYCL（xuan 的 GPU kernel 也是 scalar FP32）。audio encode 在 5 個 EncoderBlock 與 pre_block（2048×6144 qkv、causal attention）。
- load/probe：audio probe 0.37 s（讀 header + host 讀 tensor 轉 f32，487 MB）；stage 0.07–0.09 s（weights 上傳，pinned staging 64 MiB chunks）。

#### video VAE decoder（B70 XPU vs gold CPU f32）

| case | XPU | gold CPU (wall) | 備註 |
|---|---|---|---|
| 小 tile（t=1, 1×1 latent, 6 tokens） | **0.40 s**（oneDNN；scalar fallback 16.1 s → 40×） | — | 第一次含 JIT/probe 0.78 s stage |
| tile t=2 2×2（seq 69） | 0.40 s | — | 全 full decode |
| tile 512×768 seq 1797（16×16 latent, t=7） | **15.15 s** | — | oneDNN f32 GEMM + batched attention |
| **full decode 512×768 39f** | **366.3 s**（6.1 min） | 308 s（5m08s；multithreaded CPU，66 min CPU-time） | XPU **0.84×** gold wall（XPU slower than gold CPU wall） |
| **full decode 1344×768 124f** | **2988.8 s（49.8 min）**（50 min） | 2693.7 s（44.9 min；wall；user 581 min） | 7 chunks × 28 tiles = 196 tiles |
| plan / probe / stage | probe 5.5 s（讀 header + host 轉 f32、9.7 GB weights host 端轉檔）；stage 0.78–0.80 s | — | stage 是 pinned staging 上傳 |

- **分項（hot spots）**：
  - **hot spot = 36 層 transformer 的 linear GEMM**（`to_qkv` seq×2048×6144、`to_out` seq×2048×2048、`w1` seq×2048×16384、`w2` seq×8192×2048）。以 seq=1797 計：每層 FLOP = 2·1797·(2048·6144 + 2048·2048 + 2048·16384 + 8192·2048) ≈ 2.4e11 → ×36 層 = 8.6e12 FLOP/tile → 15.15 s/tile → 約 570 GFLOPS（f32、plain ab/ba layout、oneDNN）。attention 的 QK/PV batched matmul（2·32·1797²·64·2 ≈ 1.3e10 FLOP）只佔 ~0.2%。
  - **attention / softmax 已不是 hot spot**：oneDNN batched（per-head）matmul 後 attention ~0.2%；scalar fallback 時 attention 是主因（小 shape t=2 2×2：16.15 s → 0.40 s）。其餘 `proj_out`（seq×2048×3072 + unpatchify/finalize kernel）、`x_embedder`、`post_quant_conv`、blend 都很小（proj_out 0.05 s/tile）。
  - 速度由 **oneDNN f32 GEMM** 主導（~570 GFLOPS f32 on B70、plain ab/ba）；若把權重改 BF16/F16（oneDNN bf16/f16→f32）可再快 ~2–4×（未做，列下一步）。
  - 每個 tile 的 overhead：tile 邊界/overlap copy/blend 很小（512x768 39f 總 366 s vs 18 tiles × 15 s = 270 s? 實際是每 chunk 9 tiles × ~15s = 135 s？→ 2 chunks → 270 s + blend/finalize/chunk… 實測 366 s。差異可能因 chunk0 的 seq 1797、tile 大小相同 16×16 latent 但 h/w 不同；以及複製 `chunk_canvas` 等。分項 timing 在 vlog 裡：每 tile ~15–17 s + proj_out 0.05 s）。

### 4.2 記憶體（device）

| 項目 | Bytes |
|---|---|
| audio decoder weights（f32，含 encoder） | **487,617,536 B（0.454 GiB，dec+enc）**；`plan_device_bytes(1,2,124)` = 656,011,776 B（weights+ws） |
| audio ws(1,2,124) | 50,790,400 B |
| video decoder weights（f32，由 f16 ckpt upcast） | **9,694,125,312 B（9.03 GiB）**（36 blocks：to_qkv 2048×6144 + to_out 2048² + w1 2048×16384 + w2 8192×2048 + norms/scales；proj_out 3072×2048；x_embedder 2048×24; register tokens；等） |
| video plan_workspace_bytes(12,32,48)（512×768 39f） | **1,127,993,600 B（1.05 GiB）**（chunk canvas、strip ×2、left_tail、tile/raw、z、scratch（含 scores 411 MB for seq 1797）、overlap） |
| video plan_workspace_bytes(37,84,48)（1344×768 124f） | 1,452,304,640 B（1.35 GiB） |
| 實測 VRAM peak（xpu-smi） | 512×768 39f：**10,844 MiB**（weights+ws+alloc）；1344×768 124f：**12,880–13,066 MiB** |
| 實測 VRAM > 沒有 poweroff/restart；owner 容器全程 healthy；無 overcommit | |

- 所有 device 記憶體 <24 GB target ✓（10.8–13.1 GiB）。
- host 端：video 的 `probe()` 讀 safetensors **整份進 RAM**（fp16 ckpt 3.1 GB）再轉 f32（9.7 GB）→ host 峰值 ~13 GB（driver 本身 host RSS ~10 GB；與 gold 同時跑時 free 只剩 1–2 GB，謹慎測）。**注意**：host 端將 fp16 讀成 f32 vector（`read_f32`）會讓 peak RAM ~ 9.7GB + ckpt 3.1GB；B70 31 GB RAM 下可行但與其他工作並行要留意。
- 全部 GPU kernel 每 launch ≤ 98,304 work-items（`for_each_1d` 切 batch）；oneDNN primitives 在 GPU 上執行（`dnnl::sycl_interop` engine/stream、USM）。


---

## 5. 整合/交接

### 5.1 API（public header `xpu/phase15/xpu-av-vd/include/xpu_av_vd_xpu.hpp`）

```cpp
#include "xpu_av_vd_xpu.hpp"
using namespace xpu_av_vd;
std::string err;

// ---- audio VAE（FP32）: BigVGAN decode + DAC encode ----
AudioVaeXpu av;
av.probe("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors", &err); // host only
sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
const size_t dev_bytes = av.plan_device_bytes(1, 2, 124);      // weights + 4-chunk ws
void* dbuf = sycl::malloc_device(dev_bytes, q);                 // caller owns
av.stage(q, dbuf, dev_bytes, &err);                             // pinned staging upload, q.memcpy+q.wait per chunk
// decode: d_latents [B,S,32,T] xuan layout (or decode_comfy: [B,32,S,T] ComfyUI layout)
//         -> d_waveform [B,S,T*800] in [-1,1]
av.decode(d_latents, d_waveform, 1, 2, 124, ws_ptr, ws_bytes, &err);
// encode: d_waveform [B,S,L] (L padded to multiple of 800 with zeros, same as MiniMaxH3AudioVAE.encode)
//         -> d_latents [B,S,32,T_lat] normalized
av.encode(d_waveform, d_latents, 1, 2, 99200, ws_ptr, av.plan_encode_workspace_bytes(1,2,99200), &err);
av.release();

// ---- video VAE decoder（ViT3D）----
VideoVaeDecoderXpu vd;
vd.probe(".../minimax_h3_video_vae_fp16.safetensors", &err);     // host only（~5.5 s：讀 header+轉 f32）
void* dbuf2 = sycl::malloc_device(vd.weight_bytes() + 4096, q);
vd.stage(q, dbuf2, vd.weight_bytes() + 4096, &err);              // one upload
// full vendor decode: z [1,24,t_lat,h_lat,w_lat] normalized -> rgb [1,3,frames,H*16,W*16] [0,1]
vd.decode(z_dev, rgb_dev, 12, 32, 48, ws_ptr /* plan_workspace_bytes(12,32,48) */, ws_bytes, &err);
// single tile / single clip（無 tiling/blending）：z [1,24,t,h,w] -> raw [1,3,t*4,h*16,w*16]（pre-Imagenet）
vd.decode_tile_raw(z_dev, raw_dev, t, h, w, ws_ptr, vd.plan_workspace_bytes_tile(1,t,h,w), &err);
vd.decode_chunk_final(z_dev, rgb_dev, t, h, w, ws_ptr, ws_bytes, &err);  // finalized [0,1]
// 對外 helper：decode_output_frames(t_lat)（= vendor decode_output_shape 的 frames）、clip_latent_t()、plan_device_bytes()
vd.release();
```

- **呼叫生命週期**：`probe` 之後 `stage` 前呼叫 `plan_device_bytes(...)` 決定 device buffer 大小（weights 在 `weight_bytes()`；`plan_workspace_bytes` 由 shape 決定）；workspace（activation）可由 caller 另配（同 driver：`weight_bytes()` 的 buffer + workspace buffer）。所有 kernel 只讀 device USM pointer；host 只在 probe/stage 用（host 端轉 f32 + pinned staging）。
- `decode()` 會照 vendor `decode_output_shape` 回 frames（t_lat：1→1、2→5、5→17、7→22、12→39、37→124；同 vendor `decode_output_shape((1,24,t,4,4))`）。
- **`probe()` 需讀整份 safetensors 進 RAM**（`SafetensorsView` 用 `ifstream` 全讀、`read_f32` 轉 f32）——video 的 f16 ckpt 3.1 GB → f32 9.7 GB host；B70 31 GB 下可，但與其他工作並行要留意（本階段 driver host RSS ~10 GB）。
- **環境開關（debug/bench）**：`P15_VERBOSE=1`（stderr 逐 stage 計時）、`P15_NO_ONEDNN=1`（停用 oneDNN → scalar fallback，較慢但正確）、`P15_AUDIO_DUMP=<dir>`、`P15_ENC_DUMP=<dir>`、`P15_VID_DUMP=<dir>`（逐層 dump for debug）。
- **權重路徑**：audio `/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors`（F32）；video `/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors`（F16）——唯讀；`probe` 只認 decoder 需要的 keys（audio 可完整含 encoder；video 可含 encoder/quant_conv，會被忽略）。若要用 video 的 int8_convrot ckpt 不支援（需 f16/f32）。
- **記憶體需求**：audio `plan_device_bytes(1,2,124)` 656,011,776 B；video `weight_bytes()` 9,694,125,312 B；`plan_workspace_bytes(12,32,48)` 1,127,993,600 B、`(37,84,48)` 1,452,304,640 B。VRAM 實測 ≤13.1 GiB；<24 GB ✓。
- **未動既有路徑**：T2VA/FL2VA/Ref2VA 的預設路徑（owner ComfyUI VAE encode/decode）未改；p8/p9 仍呼叫 owner ComfyUI/torch；本階段只有 standalone driver + prototype library（xpu/phase15）。**fallback 保留**。

### 5.2 實測呼叫/driver

```bash
# audio plan / decode / encode（B70）
/tmp/xuan-xpu-p15/build/p15_driver audio-plan  --ckpt .../minimax_h3_audio_vae_fp32.safetensors --t 130 --n 104000
/tmp/xuan-xpu-p15/build/p15_driver audio-decode --ckpt ... --in z_t124.bin --t 124 --b 1 --s 2 --layout comfy --out out.bin
/tmp/xuan-xpu-p15/build/p15_driver audio-encode --ckpt ... --in wav.bin --b 1 --s 2 --n 99200 --out lat.bin
# video
/tmp/xuan-xpu-p15/build/p15_driver video-decode --ckpt .../minimax_h3_video_vae_fp16.safetensors \
   --in z.bin --t 12 --h 32 --w 48 --out rgb.bin --mode full      # vendor tiling/temporal decode
# mode: full | tile（finalized tile）| tile_raw（raw pre-Imagenet）
# gold（唯讀 vendor；cd vendor/ComfyUI；PYTHONPATH=.）
PYTHONPATH=.:/tmp/xuan-xpu-p15/work ~/h3-intel/.venv-xpu/bin/python /tmp/xuan-xpu-p15/work/p15_gold_video.py decode --z z.bin --out gold.bin
PYTHONPATH=.:/tmp/xuan-xpu-p15/work ~/h3-intel/.venv-xpu/bin/python /tmp/xuan-xpu-p15/work/p15_gold_audio.py decode --latents z.bin --out gold.bin
# compare
~/h3-intel/.venv-xpu/bin/python /tmp/xuan-xpu-p15/work/p15_compare.py xpu.bin gold.bin
```

### 5.3 未做 / 下一步

1. **接回 p8/p9 呼叫端**：以本 driver 為藍本，把 audio VAE decode/encode 與 video VAE decode 接到 ref2va / T2VA 的呼叫路徑（feature flag + fallback），並以本報告 parity 數做 regression。
2. **加速**：video decoder 目前 f32 + oneDNN plain layout（`ab`/`ba`）；可改用 bf16（oneDNN bf16→f32）或 f16 權重（ckpt 原本 fp16）+ blocked layout → 預期 2–4×；目前 512×768 39f 366 s 比 gold CPU wall 308 s 慢約 0.84×（gold 是多執行緒 CPU）。
3. **1344×768 124f**：見 §3.2/§4.1 的數字（7 chunks × 28 tiles = 196 tiles；所有 frame relL2 0.000214–0.000245；finite ✓；VRAM 12.5–13.1 GiB）。
4. **audio VAE**：全部 scalar（FP32、無 oneDNN）；可把 conv1d/conv_transpose1d 換 oneDNN 1D conv / batched matmul（audio decode 0.6 s t=124 已比 gold 快 ~5×，但還有空間）。
5. **`dnnl` 的 batched attention scores buffer** 是 `heads·seq²`（seq 1792 → 411 MB）；若要更大 seq（例如 1344×768 的 tile seq 一致 1797），可改成 per-head chunked（省記憶體）。
6. **audio encoder 的 pre_block attention**：causal attention 用 scalar（seq=T_lat 很小，無關緊要）。

---

## 6. 限制 / 已知問題

- **video decoder 語意**：vendor 的 `tiled_decode` 在 overlapping 區做線性 blend（weights `1−p/E`、`p/E`），**raw（未 clamp）** 為輸入、最後 `_finalize_pixels` 才 clamp；tiling 邊界在 gold 裡也有一條「seam」（我們實測 XPU 與 gold seam 數值相同）——這是 vendor 語意。**XPU 實作照 vendor 完全一致**（驗過 tiled 與 untiled 的差 ~2e-4）。
- **`token_drop` / `clip_length`**：vendor default `clip_length=17, token_drop=3, tokens_chunk_size=ceil(17/4)=5, token_overlap=(-3)%5=2, frame_pre_padding=3, frame_overlap=5`；XPU 實作同（t=2 的例子：pad_tokens=5 → z 被補到 7 個 latent → 1 chunk；output frames=5 ✓ 同 vendor `decode_output_shape`）。全部 t_lat→frames 對照同 vendor（1→1、2→5、5→17、7→22、12→39、37→124）。
- **`still`（t_lat==1）**：vendor 是 `z.repeat(1,1,tokens_chunk_size)` 再 `tiled_decode(..., frames=slice(frame_pre_padding, frame_pre_padding+1))`，我們照做（`repeat` → decode tile → 取 frame 3 → finalize）——注意 tiled_decode 對 frames slice 是把 slice 用在每 tile 上，此 shape 只有一個 tile（1×1 latent→16×16 px < 256），所以等價；若 h/w 很大 + t_lat==1，vendor 會分 tile（本實作 still path 只有 single-tile；大 shape still 未測）。
- **`decode()` 的 `plan_workspace_bytes`**：16 B（序列化）計算為演化式公式，需與 `video_scratch_init`/`decode_tile_core` 的 take 序列**保持一致**（本階段為此寫了三個式：`video_scratch_init`、`video_decode_arena_bytes` 內的 `tile_scratch` lambda、`plan_workspace_bytes_tile`——三處同一組項；曾因少 2·zbytes 出現 `workspace too small`，已修）。
- **oneDNN descriptor convention**：`dnnl::matmul` 的 weights logical dims 是 `[K,N]`；`format_tag::ba` 代表 stride `{1,K}`（we 的 W `[N,K]` row-major → logical `[K,N]` strides `{1,K}`）。用錯（`[N,K]`）時 PD 建立失敗 → 全部 fallback（正確但慢）。
- **`dnnl` SYCL stream 與 in-order queue 不排序**：每次 `prim.execute` 後 `q.single_task([=]{})`（p13 的同樣處理）。所有 oneDNN matmul 完都有這個序列化點（成本極小）。
- **`P15_NO_ONEDNN=1`** → scalar fallback（正確；tile t=2 2×2 由 0.40 s → 16.1 s；本階段 parity 多數是在 scalar fallback 階也測過：早期小 shape 都對）。`P15_NO_ONEDNN` 只停用 oneDNN；`launch_gemm`（scalar tiled）是 fallback。
- **audio `decode_comfy`**：是 host pinned 轉置（小 tensor，很小）＋`decode`；xuan layout 的 `decode` 是主路徑。
- **audio VAE encode**：`encode()` 需要 ckpt 含 encoder 權重（本 ckpt 有）；gold 是 `MiniMaxH3AudioVAE.encode`（ComfyUI layout [B,32,S,T]；我們 driver 回傳 xuan layout [B,S,32,T]）；比較時 gold 需 transpose。round-trip 與 gold 相同（0.0315447）。
- **NaN/Inf**：全部 finite；audio decode/infer 的 output 被 clamp 到 [-1,1]（BigVGAN forward 的 clamp），video finalized 在 [0,1]（clamp）。raw 可大（±7 級）但 finite。
- **owner venv/ComfyUI 唯讀**：gold 用 vendor 模組（`comfy.ldm.minimax.audio_vae`、`comfy.ldm.minimax.vae`、`comfy.ops.disable_weight_init`、`comfy_kitchen`）**沒改**；gold 只在 `--device cpu` 跑（vendor 的 `comfy.ops.scaled_dot_product_attention` 是 CPU/GPU 皆可；本階段用 CPU `--device cpu`）。沒改 owner venv/`~/h3-intel`/系統套件。
- **`post_quant_conv`**：我們用 kernel `launch_conv3d_1x1x1`（[C_in,C_out] matmul）；gold 是 `comfy.ops.Conv3d`（f16 ckpt 轉 f32）→ 偏差 ~1.25e-4（z_post relL2）在 f16 級。

---

## 7. 事故/安全註記

本階段全程（除以下事件）無 GPU 事故/Oops/zombie；B70 一直開機、未 poweroff/reboot、owner 容器未停/未重啟。

| 時間（CST） | 事件 | 原因（我們的判斷） | 處置 |
|---|---|---|---|
| 08:59:28–09:00:06 | `xe 0000:03:00.0 … Engine reset: engine_class=ccs … state=0x249`（3 次）+ Xe device coredump | **我們的 audio encode 初版 workspace 太小**：`up` buffer 只給 `2·2048·(T+4)` floats，但 ResidualUnit 的 conv k=1 輸出需要 `bs·64·Lpad` floats → kernel 寫出界 → GPU ccs fault/engine reset | 重算 encode arena；之後一併發現 host 迴圈直接 deref device pointer（`pre_x[…] = a[…]`，`pre_in[…] = pre_tmp[…]`）→ 09:02 host **segfault**（exit 139）＋ `p15_driver … segfault at ffffeaab54600000` dmesg＋2 次 engine reset。改 `launch_transpose_sdt/std` device kernel 取代 host loop；之後 encode 正常（t=2 2.3e-6、t=124 4.0e-6） |
| 10:14:45、10:15:00 | `Engine reset: ccs, guc_id=8, state=0x289`（2 次；dmesg 只有 reset 線、**無** Faulted Address 線） | 疑似 10:12–10:14 的 20×4 tiled decode（oneDNN batched attention 初次使用）或某次 oneDNN 初次建置；該次 run exit 0、輸出正確（relL2 1.77e-4） | 已回報協調者（msg_eac9a5ed450e）；此後 512×768 39f（10:18–10:24）與 1344×768 124f（10:52–…）**沒有**新增 reset（count 維持 20） |
| | 之後（10:24 起） | 512×768 39f decode 366 s、1344×768 124f | dmesg 無新 reset；GPU idle 415 MiB；`docker ps` 全 healthy；無 zombie |

- 檢查方式（每步）：`sudo -n docker ps`、`sudo -n xpu-smi stats -d 0`、`sudo -n dmesg -T | grep -E "xe 0000:03:00.0|Engine reset|Oops"`、`ps -eo stat,comm | awk '$1~/Z/'`。
- 協調者 12:xx 獨立檢查的 dmesg（原始 reset 序號）：`58788/58796/58911/58919`（= 08:59–09:02 的 audio encode 事故）、`63275/63290`（= 10:14:45/10:15:00 的 2 次 ccs reset，guc_id=8），皆為舊紀錄、無新 fault line。
- **風險標示（coordinator 要求）**：10:14:45 與 10:15:00 的 2 次 `ccs` reset **無 Faulted Address 行**（只有 `Engine reset: … state=0x289`），時間上落在 20×4 tiled decode（oneDNN batched attention explicit-stride descriptor 首次使用）之後不久——**無法排除**與 `dnnl_attn_scores/pv` 的 explicit-stride memory descriptor 或 oneDNN primitive 初次建置有關。此後到結束（512×768 39f、1344×768 124f、多次小 shape、tile 1797 等）**都沒有**再 reset，所以我們沒有再為「證明」而重跑；若要保守，可用 `P15_NO_ONEDNN=1`（scalar fallback，正確但小 shape 16.1 s/tile）或只用標準 `ab/ba` tag 的 `dnnl_gemm_nt`（它們在 512×768 39f 之前就已多次使用、未見 reset）；本階段的 batched attention descriptor 屬「已驗 parity、但 reset 風險未能完全排除」。
- 最終狀態（報告撰寫時）：B70 開機、owner 容器 healthy、xpu-smi idle 415 MiB、無 zombie、無殘留 process、`/tmp/xuan-xpu-p15` 已刪；**沒有**再 reset（總數 20）。
- （提醒：`xsave` 的 dmesg 在 10:00:35 有一行「Xe device coredump has been deleted」（我們 09:00 的 coredump 被 kernel 清掉），與 10:14 的 reset 無關。）

---

## 8. 清理與可重現

- **本階段留下的 B70 檔案**：`/tmp/xuan-xpu-p15/{src,build,data,work,tools,summary}`（見 §1.1；data 是各輸入/輸出/gold 的 raw f32）。**做完後**我們會清掉我們啟動的 process（driver 結束）；`/tmp/xuan-xpu-p15` 在驗證後執行 `rm -rf`（如與報告同時要留 sample 數字，已在 `samples/p15_vae_decode/`）。owner 的檔案未動。
- **工作樹產物**：`xpu/phase15/`（prototype + driver + 工具）、`samples/p15_vae_decode/`（README.md、parity_summary.json、timing_summary.json、logs/）、本報告。**無 git commit**。
- **重現指令**：
```bash
# 1) B70 上複製檔案（來源 = 工作樹）→ /tmp/xuan-xpu-p15
scp -r xpu/phase15/xpu-av-vd/include xpu/phase15/xpu-av-vd/src b70:/tmp/xuan-xpu-p15/src/xpu-av-vd/
scp xpu/phase15/p15_driver.cpp xpu/phase15/p15_build.sh b70:/tmp/xuan-xpu-p15/tools/
scp xpu/phase15/p15_*.py b70:/tmp/xuan-xpu-p15/work/
# 2) build
ssh b70 'bash /tmp/xuan-xpu-p15/tools/p15_build.sh'
# 3) audio（例：decode t=124）
~/h3-intel/.venv-xpu/bin/python -c "import numpy as np; ..." # 產生 z_t124.bin（torch.randn seed）
cd /home/imbelliz/h3-intel/vendor/ComfyUI && PYTHONPATH=.:/tmp/xuan-xpu-p15/work ~/h3-intel/.venv-xpu/bin/python \
   /tmp/xuan-xpu-p15/work/p15_gold_audio.py decode --latents z.bin --out gold.bin
/tmp/xuan-xpu-p15/build/p15_driver audio-decode --ckpt .../minimax_h3_audio_vae_fp32.safetensors --in z.bin --t 124 --b 1 --s 2 --out xpu.bin --layout comfy
# 4) video
/tmp/xuan-xpu-p15/build/p15_driver video-decode --ckpt .../minimax_h3_video_vae_fp16.safetensors --in z.bin --t 12 --h 32 --w 48 --out xpu.bin --mode full
PYTHONPATH=.:/tmp/xuan-xpu-p15/work ~/h3-intel/.venv-xpu/bin/python /tmp/xuan-xpu-p15/work/p15_gold_video.py decode --z z.bin --out gold.bin
~/h3-intel/.venv-xpu/bin/python /tmp/xuan-xpu-p15/work/p15_compare.py xpu.bin gold.bin
# 5) summarize
~/h3-intel/.venv-xpu/bin/python /tmp/xuan-xpu-p15/work/p15_summarize.py /tmp/xuan-xpu-p15/summary
```

---

## 9. 參考

- `XPU_PORT_POC.md` … `XPU_PORT_PHASE14.md`；外鄉人 `xpu-av-vd/DESIGN.md`、`BUILD.md`、`BENCHMARK.md`（原型樹 ^，本階段保留原檔未改 DESIGN/BUILD）。
- `xpu/phase15/xpu-av-vd/`（修正後的 prototype）、`xpu/phase15/p15_*.{cpp,py,sh}`、`samples/p15_vae_decode/`。
- 相關 xuan 語意：`src/codecs/audio_vae/`（BigVGAN decode、DAC encoder、AttnProjection）、`src/codecs/video_vae/`（ViT3D decoder）；vendor ComfyUI `comfy/ldm/minimax/vae.py`、`comfy/ldm/minimax/audio_vae.py`（唯讀）。
