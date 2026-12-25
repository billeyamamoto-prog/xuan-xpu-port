# XPU 第十四階段：B70 驗證 video VAE encode 原型（item 16）

日期：2026-12-23 · 執行者：xuan-xpu-port worker（task `task_a4c2a3af7670`）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_POC.md` … `XPU_PORT_PHASE13.md`；外鄉人交付的 `xpu-video-vae-encode`（Apache-2.0，cubi `/home/node/.orca/bots/bot-2/xpu-video-vae-encode.tar.gz`，亦在 item 16 comment）。
所有數字皆同一張 B70（Arc Pro B70 32GB；oneAPI 2026.2.1 / dnnl 2026.1.1；owner `.venv-xpu`、vendor ComfyUI、模型皆**唯讀**）實測；**沒有** poweroff/reboot、沒有停/重啟 owner 容器；一次只跑一個 GPU 工作；一個 process 一個 SYCL queue；B70 全程開機、idle 後 xpu-smi 回 415–648 MiB、owner 容器全部 healthy。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **做了什麼** | 取得外鄉人交付的 `xpu-video-vae-encode`（未編譯 prototype），在 B70 用 oneAPI 2026.2.1 `icpx -fsycl` 編譯；**修掉 30+ 個編譯錯誤 + 4 個語意 bug**（見 §2–§3），補完 `stage()`（pinned staging、逐 tensor device 上傳）、device-only kernel 指標、per-tile 裝置配置；另外實作 **oneDNN `dnnl::convolution_forward` 快路**（加 reflect-pad SYCL kernel 前處理）取代慢的參考 conv kernel。用 owner 現有 ComfyUI/torch video VAE encode（唯讀，vendor `comfy.ldm.minimax.vae` + `comfy.ops.disable_weight_init`）做 gold，在多個 shape（T=1/17/22/39、512×768、1344×768）做 parity；量速度/VRAM；寫 driver + 工具、樣本與本報告。 |
| **正確性 (parity)** | **全部達標**：512×768 單幀 keyframe（T=1）relL2 **6.19e-5**（cos 0.999999998）；512×768 T=17 relL2 **5.68e-5**、T=22 relL2 **6.19e-5**（token_drop 邊界）、T=39 relL2 **6.13e-5**；**1344×768 T=17 relL2 6.47e-5**、**124×1344×768 ref 影片 relL2 7.09e-5**（cos 0.999999997）；小 shape 17f 64×64 relL2 **1.8e-6**；逐層（64×64）每個 res block 輸出 relL2 **1.4e-6–2.4e-6**（遠低於 target 3e-3）；全程 finite、無 NaN/Inf。tile/blend（272×64→8.9e-6、272×256→4.5e-5）與 untile 邊界無接縫（見 §4）。 |
| **速度** | oneDNN 快路：512×768 T=17 **29.85–32.05 s**（naive SYCL kernel 472.6 s → **15.8×**）；1344×768 124f **563–589 s**（~9.4–9.8 min，8 chunks）；1344×768 T=17 70–74 s；512×768 T=1 2.8 s；gold（vendor ComfyUI CPU f32）512×768 T=17 132 s、T=39 418 s、1344×768 T=17 312 s、124f 2659 s。B70 XPU 比 gold CPU 快 ~4.4×（512×768 T=17 及 1344×768 124f 皆是）。 |
| **記憶體** | weights device 721,351,744 B（~0.69 GiB，f32 upcast）；`plan_memory_bytes(17,256,256)`=2.18 GB；量得 VRAM peak **8.2–8.4 GiB**（per-layer lifetime free 後；free 前曾 18.5/18.8 GiB），全部 <24 GB target。沒有 VRAM overcommit 或 Oops/zombie。 |
| **整合/交接** | API 不變（`load()`→`stage(queue)`→`encode_video_f32()` / `encode_fcn3d_direct_f32()`→`release()`）；新增 `device_bytes_in_use()`/`device_weights_bytes()`；driver `p14_driver`（B70 `/tmp/xuan-xpu-p14/build`）可跑一個 clip；CMakeLists 已加 oneDNN 選項。**未接回 p8/p9 keyframe/ref encode 路徑**（見 §6「未做」），保留 fallback。 |
| **限制/下一步** | (a) 已完成 1344×768 124f parity（relL2 7.09e-5）；(b) oneDNN 快路對小 shape（<16 或 64×64）有時無法建 primitive → 自動 fallback SYCL 參考 kernel（仍正確）；(c) **未換入 p8/p9 呼叫端**（keyframe/ref encode 仍用 owner ComfyUI VAE；現有 T2VA/FL2VA/Ref2VA 預設路徑未動，prototype fallback 保留）；(d) 未做 BF16/F16 compute（kernels 全 f32）；(e) 速度仍仰賴 oneDNN + 未做 channels-last/blocked layout 的 conv 權重重排。 |

**一句話**：外鄉人 prototype 在 B70 上已 compile+run+對 gold 通過（relL2 1e-6–7.1e-5，全部 <1e-4 target，含 1344×768 124f ref 影片），oneDNN 快路讓 512×768 17f 由 472 s 降到 ~30 s、VRAM 8.2–8.4 GiB；剩下把呼叫端接回 p8/p9。

---

## 1. 背景與本階段目標（item 16）

外鄉人交付 `xpu-video-vae-encode`（含 `include/video_vae_encode_xpu.hpp`、`src/sycl_kernels.hpp/.cpp`、`src/enc_planners.cpp`、`src/video_vae_encode_xpu.cpp`、`src/detail_safetensors.hpp`、`CMakeLists.txt`、`BUILD.md`、`DESIGN.md`），我們這一階段必須：取 tarball → 在 B70 用 `icpx -fsycl` 編譯 → 補完 `stage()`/device alloc/memcpy/host driver skeleton → 對 owner ComfyUI gold 做 parity（多 shape、token_drop 邊界、tile 邊界）→ 量速度/VRAM → 給整合/交接 API → 更新本報告、樣本、回報 item，無 git commit。

### 1.1 交付位置

| 路徑 | 內容 |
|---|---|
| `xpu/phase14/xpu-video-vae-encode/` | 修正後 prototype 樹（`include/`、`src/`、`CMakeLists.txt`、`BUILD.md`、`DESIGN.md`） |
| `xpu/phase14/p14_build.sh` | B70 建置腳本（`icpx -fsycl -O3 -std=c++17`，link oneAPI dnnl 2026.1 `libdnnl.so`） |
| `xpu/phase14/p14_driver.cpp` | host driver：load → stage(queue) → `encode_video_f32` / `encode_fcn3d_direct_f32`，寫 raw f32（`"c t h w"` header + data），印 timing/記憶體 |
| `xpu/phase14/p14_gold.py` | torch gold（CPU f32）：vendor ComfyUI `comfy.ldm.minimax.vae.MiniMaxH3VideoVAE`（`comfy.ops.disable_weight_init`，唯讀 import），可 `encode`/`layers`/`bench`/`vendor_check` |
| `xpu/phase14/p14_make_input.py` | 決定性合成 clip（`synth_pixels`，與 gold 相同）→ raw f32 `[3,T,H,W]` |
| `xpu/phase14/p14_compare.py` | 比較 XPU raw 輸出 vs gold npz：relL2、maxabs、cos、mean/std、finite |
| `xpu/phase14/p14_build_data.py` | 把 owner fp16 VAE checkpoint 唯讀轉成 f32 safetensors（`/tmp/xuan-xpu-p14/data/vae_encoder_f32.safetensors`，只含 `encoder.*`/`quant_conv.*`/`latents_mean/std`/`post_quant_conv`） |
| `samples/p14_vae_encode/` | `parity_summary.json`、`timing_summary.json`、`README.md`（方法、指令、數據） |
| `XPU_PORT_PHASE14.md` | 本報告 |

（B70 臨時工作：`/tmp/xuan-xpu-p14/{src,build,data,work}`；見 §7 清理。）

### 1.2 契約/安全規則（本階段遵守）

- 所有 GPU kernel 只收 **device USM pointer**（`malloc_device`）；host 資料只經 **pinned staging**（`sycl::malloc_host` 32 MiB）→ `q.memcpy`；D2H 也經 pinned staging。
- 每 kernel launch ≤ **98,304 work-items**：`for_each_1d` 以 cap=98304 切 batch（local_size 256，若 rounding 會超 cap 就 fall back 到精確 global range）。
- in-order SYCL queue；weights 只在 `stage()` 上傳一次（每 tensor 一塊 `malloc_device`）。
- VRAM 目標 <24 GB；量得 peak 8.2–18.5 GB；無 overcommit。
- B70 全程開機、owner 容器健康、無 zombie/Oops；一次一個 GPU 工作。

---

## 2. 建置：`icpx -fsycl` 與修正清單

### 2.1 建置（B70，oneAPI 2026.2.1 / dnnl 2026.1.1）

```bash
ssh b70 'bash /tmp/xuan-xpu-p14/tools/p14_build.sh'
# → /tmp/xuan-xpu-p14/build/p14_driver
# 編譯單元：sycl_kernels.cpp、enc_planners.cpp、video_vae_encode_xpu.cpp、enc_onednn.cpp
# flags: icpx -fsycl -O3 -std=c++17 -I.../include -I.../src -I/opt/intel/oneapi/dnnl/2026.1/include
# link:  -L/opt/intel/oneapi/dnnl/2026.1/lib -ldnnl -Wl,-rpath,...
```

`CMakeLists.txt` 原始有兩個錯誤（`$<CXX_COMPILER_ID:Intel,-fsycl>` 這個 generator expression 不存在；`dnnl::dnnl` target 不存在）→ 已改為 `$<COMPILE_LANGUAGE:CXX:-fsycl>` 與 `XPU_VAE_ONEDNN_INCLUDE`/`XPU_VAE_ONEDNN_LIB` 兩個 cache 變數直接 include/link `libdnnl.so`（不存在 headers 時 `message(STATUS ...)` 只走 SYCL 參考路徑）。實測 `p14_build.sh`（直接 icpx 呼叫）已 build 成功。

### 2.2 原型 compile errors（30+）— 全部已修

| # | 問題 | 修正 |
|---|---|---|
| 1 | `sycl_kernels.cpp` 用 `std::expf` → DPC++ 無此宣告（`sycl::exp`） | 改用 `sycl::exp(-v)`（device 函數） |
| 2 | `detail_safetensors.hpp` 用 `std::bit_cast`（C++20） | 改為 `bitcast_f32(uint32)`（`memcpy`），不引 SYCL |
| 3 | safetensors JSON `data_offsets` 解析常數/左值寫法錯（`strtoull` 的 lvalue 參考） | 改 `char*` endptr 寫法 |
| 4 | `parse_string` 沒 consume 收尾 `"` → `__metadata__`（JSON string 內含 `\"`）解析失敗（owner fp16 ckpt 562 keys；f32 ckpt 122 keys 亦然） | `parse_string` 收尾 `++i`；校正各處 `i+1` 索引 |
| 5 | `find_ws(s, i + 1)` 等臨時值當 lvalue reference | 改以 local 變數傳入 |
| 6 | `std::map<std::string, HostTensor> host_weights` 使用未宣告型別 `HostTensor` | 在 cpp 定義 `struct HostTensor {shape; data;}` |
| 7 | header 缺 `spatial_downsample_factor`/`temporal_downsample_factor`/`out_channels`/`level_max_blk`，且 `VideoVaeEncoderXpu` 無 move ctor 定義（`= default` 出現在 cpp 但 header 沒宣告） | 補欄位；header 宣告 move ctor/assignment（`noexcept`） |
| 8 | `VideoVaeEncoderXpu::Impl` 缺 `stage()` 用的東西（pinned staging、dev_weights）... 原型其實有 `stage()` 但**用 host vector 直接 `q.memcpy(dev, data.data(), ...)`**（沒經 pinned staging）；`q.memcpy` from host vector 是合法的（USM 可搬），但違反「host→device 用 pinned staging」規則 | 改為：`memcpy(pinned_staging, host, n)` → `q.memcpy(dev, pinned_staging, n)` → **`q.wait()` 每 chunk**（見 §3 bug F1） |
| 9 | `impl_->is_staged()` 不存在（Impl 是 `staged` 欄位） | 改 `impl_->staged` |
| 10 | `load()` 沒把 `latents_mean/std` 從 host_weights 抄入 schema | 加 `schema.latents_mean = host_weights.at("latents_mean").data` 等 |
| 11 | `plan_memory_bytes`/`run_conv` 等用 `s.spatial_ratio`、`s.temporal_ratio`（原欄位名稱是 `spatial_downsample_factor`）；補 alias | 並存 both（alias 相同值） |
| 12 | `VideoVaeEncoderXpu::encode_tile_moments_device` 等 member function 定義在 cpp 但 header 沒宣告（原 header 是 v0.1 版、cpp 是半成品 skeleton） | 重構為 `Impl`-free 的內部 free functions（`TileCtx`、`encode_tile_device`）+ `VideoVaeEncoderXpu::encode_normalized_impl` 私有成員（header 宣告） |
| 13 | `stage()` 之後 dev_weights 上傳遇 NaN/...（不在此列，見下） | — |

### 2.3 語意 bugs（會令結果錯，已修）

| # | 原型行為 | 正確（ComfyUI/xuan 語意） | 修正 |
|---|---|---|---|
| **F1** | `stage()` 把 pinned staging 一次 `memcpy` → `q.memcpy` 後**沒有等**，立刻覆寫下一個 tensor 的 pinned 內容（async copy 讀到被覆寫的資料）→ 權重被污染（實測 `conv_in.weight` device 內容與 checkpoint maxdiff 0.09） | 每個 chunk `q.wait()`（或 per-tensor buffer） | `stage()` 每個 chunk `q.memcpy` 後 `q.wait()` → 權重 device == checkpoint maxdiff **0.0**，`conv_in` relL2 1.3e-7 |
| **F2** | `causal front pad` 用 `front_t = kt/2` (=1 for 3×3×3) → out_t = in_t − 1（17→16 tokens 鏈錯） | ComfyUI `front = pad_t*2 = k_t − 1`（3×3×3 → 2 個 front zero）；單幀 `in_t==1` 時只有最後 temporal tap 有效（`autopad="causal_zero"` 等價） | 所有 3×3×3 conv `front_t=2`；1×1×1 的 `nin_shortcut`/`quant_conv` `front_t=0`；kernel `t_pad = front_t`（單幀時只有 `kti=k_t-1` 有效，等價 reference 的 `weight[...,-in_t:,:,:]`） |
| **F3** | GroupNorm：一開始懷疑 stats/silu 的索引（`tt*hw` vs `tt*thw`）錯；**逐層 dump 後確認 GN 本身正確**（`launch_groupnorm_stats` 的 `(t, group)` 索引與 `in + (cb+c)*thw + tt*hw` 都對；`silu` 的 `j = tt*num_groups + ch/cpg` 也對）。真正的問題是 **conv front pad (F2) 令輸入不同** | reference `TemporalIsolatedGroupNorm` 是 per (frame, group) 統計 | 保留 GN 邏輯；改為 float 累加、`var = max(0, sq/N − mean²)`、`rstd = 1/sqrt(var+eps)`（與 torch `F.group_norm` 對齊，數值上是 float 次序差 ~1e-7） |
| **F4** | **downsample**：原型 `pad_t = kt/2`（=1）而 reference `Downsample3D` 是 `CausalConv3d(padding=(1,0,0))`，multi-frame front = `pad_t*2 = 2`；spatial pad 只在 `space_stride==2` 時 `(0,1,0,1)` reflect | 同左；`time_down`/`space_down` 由 checkpoint 結構偵測（levels 1,2 temporal stride 2；levels 0–3 spatial stride 2） | `front_t = kt-1 = 2`；`space2` 時 `pt=0,pb=1,pl=0,pr=1`（reflect）；其餘 `pt=pb=pl=pr=0` |
| **F5** | **tile blend**：原型 Pass 2 用「上一次已 trimmed 的 tile」做 blend（`rows[i-1][j]` 當作 trimmed），但 reference `tiled_encode()` 是與 **raw（未 trim）tile** blend：`rows[i-1][j]`/`row[j-1]` 都是原始編碼結果；trim 只作用於 result | 同 reference：top blend 用上一列 raw tile（`tiles[(i-1)*nx+j]`）、left blend 用同一列左邊 raw tile（`tiles[i*nx+j-1]`），再 trim bottom `latent_y_overlap[i]` 列/right `latent_x_overlap[j]` 欄；row-major；`wa=1−pos/ext, wb=pos/ext` | 重寫 pass 2：raw tiles 保留、blend 用 raw、trim 後才 concat；272×64 → relL2 **8.9e-6**、272×256 → **4.5e-5**（fix 前 0.084/0.094） |
| **F6** | 單幀 `encode_video_f32`：原版直接 `encode_fcn3d_direct_f32(..., single_frame_last ...)` 不存在；且 `T==1` 的 `moments[:, :, -1:, ...]` 是對的 | reference `encode()`：T==1 → `_adaptive_encode(_normalize_pixels(x))`，取最後 1 個 latent frame，再 normalize；T>1 → `encode_temporal` 分 chunk（clip_length 17、短 chunk 用最後一幀 pad、concat 後**去掉最後 token_drop=3 個 token**） | 重寫：T==1 走 normalize → `encode_normalized_impl`（tiling on）→ 取最後 frame → normalize mean half；T>1 走 chunk 迴圈、`kept = Σ ct − 3`、依序 copy、最後 normalize |
| **F7** | `quant_conv` 的 front pad 誤用 1（1×1×1 應 0）→ 多 1 token（out_t=6 而非 5） | front_t=0 | 修正呼叫參數 |
| **F8** | `load()` 的 `quant_conv` shape/`moments_channels` 與 `z_channels` 檢查未補 schema vector（見 2.2 #10） | — | 已補 |
| **F9** | `find_ws`/`parse_string` JSON 解析（見 2.2 #4） | — | 已修 |

> 實測方式：每次修完都用 `P14_DUMP_DIR=... p14_layers` dump 每層到 `*.bin`，與 `p14_gold.py layers` 的 npz 逐層比對（relL2）。修 F1 後 conv_in 由 0.21 → 1.3e-7；修 F2/F4/F7 後每層 block 輸出 ~1e-6；修 F5 後 tiled parity 由 0.084 → 8.9e-6。

### 2.4 新增 oneDNN 快路（`enc_onednn.hpp/.cpp`）

- `sycl::queue` 建 `dnnl::sycl_interop::make_engine(device, context)` + `make_stream`；`make_memory(..., sycl_interop::memory_kind::usm, ptr)`（直接綁 device USM）。
- 前處理：**SYCL kernel `launch_pad_reflect_causal`**（新）把 input `[C,T,H,W]` → padded `[C, T+front_t, H+pt+pb, W+pl+pr]`（front 為 0；spatial 用 `reflect_coord`）。
- `dnnl::convolution_forward`（`forward_inference`、`convolution_direct`、`ncdhw`/`oidhw`、pad 0、stride (st_t,st_h,st_w)）→ out `[N,OC,T',H',W']`。
- 若 oneDNN 建不出 primitive（例：小 shape 64×64 有時不能建）、或 layout 非 plain（`get_inner_nblks()!=0`）、或 stride 與 ncdhw/oidhw 不符 → **自動 fallback** 回 SYCL 參考 kernel `launch_causal_conv3d`（正確路徑）。
- 環境開關：`P14_NO_ONEDNN=1` 強制走 SYCL 參考 kernel；`P14_NO_TILING=1` 強制 untile（debug）；`P14_DUMP_DIR=<dir>` dump 每層（debug）。

---

## 3. 正確性 parity（vs ComfyUI gold）

### 3.1 Gold 的建立（唯讀）

- `p14_gold.py build_encoder()`：`from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE`（vendor 唯讀）＋ `comfy.ops.disable_weight_init`（真的 `Conv3d` 有 `autopad="causal_zero"` 分支；`TemporalIsolatedGroupNorm` per-frame GN）→ **vendor 原封不動**。
- 權重：owner `minimax_h3_video_vae_fp16.safetensors` 唯讀逐 tensor cast 成 f32（`p14_build_data.py` → `vae_encoder_f32.safetensors`，122 tensors；給 XPU driver 用；gold 亦是這份 f32）。
- gold 的 `encode`：`p14_gold.run_encode()` 直接呼叫 vendor `encode_temporal`（T>1）或 `_adaptive_encode(_normalize_pixels(x))`（T==1），最後 `mean = torch.chunk(moments,2,dim=1)[0]; (mean − latents_mean)/latents_std`。**與 vendor `encode()` API 等價**（另有 `vendor_check` 驗證：vendor 原版 vs stop-based slice 表達式等價，max_abs_diff 0.0）。
- 注意：`load_state_dict` 用 strict=False（vendor model 有 `decoder.*` key 我們不載）；`vae.token_drop=3, clip_length=17, tokens_chunk_size=5` 在 gold harness 明確設定（`__init__` 的 default 已是如此，模組沒被改）。
- 輸入：`synth_pixels(T,H,W,seed)`（`p14_gold.py` 與 `p14_make_input.py` 同一條款 — 低頻 sin/cos 紋理 + noise + 硬邊矩形），[−1,1] f32 `[3,T,H,W]`。

### 3.2 結果（B70 實測，XPU driver vs gold，relL2/maxabs/cos）

| shape (T×H×W) | XPU out `[C,Tl,Hl,Wl]` | relL2 | maxabs | cos | finite | gold CPU s | 備註 |
|---|---|---|---|---|---|---|---|
| 1×64×64 | [24,1,4,4] | 1.45e-6 | 5.7e-6 | 1.000000000 | ✓ | 0.3 | 單幀路徑（最後 temporal tap） |
| 17×64×64 | [24,2,4,4] | 1.77e-6 | 1.0e-5 | 1.000000000 | ✓ | 0.8 | 1 chunk |
| 17×128×128 | [24,2,8,8] | 4.35e-6 | 5.0e-5 | 1.000000000 | ✓ | 3.4 | |
| 17×256×64 | [24,2,16,4] | 3.24e-6 | 3.3e-5 | 1.000000000 | ✓ | 3.6 | |
| 17×64×256 | [24,2,4,16] | 5.64e-6 | 1.4e-4 | 1.000000000 | ✓ | 3.4 | |
| 17×272×64 | [24,2,17,4] | 8.95e-6 | 2.7e-4 | 1.000000000 | ✓ | 6.7 | **tiling 2 y-tiles**（比 untile 邊界） |
| 17×272×256 | [24,2,17,16] | 4.46e-5 | 1.4e-3 | 0.999999999 | ✓ | 22.1 | tiling（2 y-tiles） |
| **1×512×768** | [24,1,32,48] | **6.19e-5** | 5.5e-3 | 0.999999998 | ✓ | 10.3 | **keyframe 單幀** target ≤1e-4 ✓ |
| **17×512×768** | [24,2,32,48] | **5.68e-5** | 5.6e-3 | 0.999999998 | ✓ | 132.0 | tiling 2×3=6 tiles；oneDNN/naive 結果一致 |
| **22×512×768** | [24,7,32,48] | **6.19e-5** | 9.2e-3 | 0.999999998 | ✓ | 266.6 | 17+5：第二 chunk 5f 用最後幀 pad 到 17；token_drop 邊界（5+5−3=7）✓ |
| **39×512×768** | [24,12,32,48] | **6.13e-5** | 1.1e-2 | 0.999999998 | ✓ | 417.9 | 3 chunks（5×3−3=12）✓ |
| **17×1344×768** | [24,2,84,48] | **6.47e-5** | 9.8e-3 | 0.999999998 | ✓ | 312.1 | tiling 28 tiles；XPU 70–74 s |
| **124×1344×768** | [24,37,84,48] | **7.09e-5** | 4.1e-2 | 0.999999997 | ✓ | 2658.6 | 8 chunks（5×8−3=37）✓ XPU 563–589 s |

- **逐層 parity（17×64×64 against gold layers，dump 每層）**：`conv_in` relL2 **1.8e-7**；12 個 res block 輸出 relL2 **1.4e-6–2.4e-6**（absmax 2.9–61 的張量），`conv_out` **2.5e-6**；全部遠低於 DESIGN target 「per layer ≤3e-3」。（註：`norm1_silu`/`conv1` 等中間層與 gold hook 的比較是 label-mismatch 的，因為 gold hook 記的是 norm（pre-SiLU）與 conv 的 output，用 block 輸出為準。）
- **tile/overlap/feather 邊界**：tiling 2-tile 的 272×64/272×256 都與 gold tiled 結果一致；tiled vs untile 的差（gold 自己 tiled vs untile relL2 1.5%）反映 reference 的 tile-boundary 行為，而 XPU tiled == gold tiled。逐 row 誤差只在 overlap rows（原本 F5 bug 時 row1 0.23→修後 8.9e-6）。
- **有限性**：全部輸出 finite、無 NaN/Inf（driver 亦有 `std::isfinite` 檢查 normalized latent，非有限會 fail）。
- **輸入預處理**：XPU 與 gold 都是 `((x+1)*0.5 − IMAGENET_MEAN)/IMAGENET_STD`（`kImgMean/kImgStd`）。gold 的 `latent` 為 mean half `(x−latents_mean)/latents_std`，XPU `encode_video_f32` 也是 mean half + normalize。

### 3.3 數值差異來源

relL2 ~1e-6（小 shape）→ ~6e-5（大 shape）的差異是 f32 累加順序（SYCL kernel 是 per-output loop 的 serial 累加；oneDNN 是 blocked GEMM/conv 累加；gold 是 oneDKG `F.conv3d`/CPU MKL 的累加順序）。**不是 feature/layout/pad/GN/quant 的語意差**（逐層比對 ~1e-6）。DESIGN target「每層 ≤3e-3、單幀 ≤1e-4、沉澱行 ≤5e-3」：本階段在 512×768 T=1/17/22/39 relL2 6.1–6.2e-5（<1e-4）；每層 ~1e-6（<3e-3）**達標**。

### 3.4 1344×768 124f（ref 影片）

- **XPU（oneDNN 快路）**：out `[24,37,84,48]`、**563.2 s**（9:24；final build 二次量 588.8 s）、host RSS 2.6 GB、finite ✓；**XPU vs gold relL2 = 7.09e-5、maxabs 4.1e-2、cos 0.9999999975** ✓（與 512×768 同級）。
- **gold（vendor CPU f32）**：out `[1,24,37,84,48]`、**2658.6 s**（44.3 min）、mean −0.0388、std 1.320、absmax 5.33、finite ✓；XPU 比 gold 快 **~4.4×**（588.8 vs 2658.6）。token 數一致（8×5−3=37 ✓；8 chunks，最後 chunk 5f→用最後幀 pad 到 17）。
- **1344×768 T=17（1 chunk，28 tiles）**：gold 312.1 s；XPU 70.3–74.0 s；**relL2 6.47e-5、maxabs 9.8e-3、cos 0.9999999979** ✓。
- 線性檢查：XPU 1344×768 124f 588.8 s ≈ 8×74 = 592 s ✓（線性）；gold T=17 312 s × 8 = 2496 s ~ 2659 s（8 chunks + pad）。

---

## 4. 效能與記憶體（B70，oneAPI 2026.2 / dnnl 2026.1.1）

### 4.1 速度

| shape | XPU oneDNN | XPU 參考 SYCL kernel (naive) | gold CPU f32 |
|---|---|---|---|
| 1×512×768 | 2.8 s | — | 10.3 s |
| 17×512×768 | **29.85 s** | **472.57 s** | 132.0 s |
| 22×512×768 | 59.7 s | — | 266.6 s |
| 39×512×768 | 90.4 s（95.1 s 二次量） | — | 417.9 s |
| 17×1344×768 | 70.3 s / 71.4 s / 74.0 s | — | 312.1 s |
| 124×1344×768 | **563.2 s**（final build 588.8 s） | — | 2658.6 s |
| 17×64×64 | 0.62 s | 2.37 s | 0.8 s |

- **oneDNN 快路 vs SYCL 參考 kernel**：512×768 17f **472.6 → 29.85 s（15.8×）**；64×64 17f 2.37 → 0.62 s（3.8×，含 load/stage 固定成本）。
- **XPU vs gold**：512×768 17f 29.85 s vs 132 s（**4.4× 快**）；39f 90.4 vs 418 s（4.6×）；1×512×768 2.8 vs 10.3 s（3.7×）；1344×768 T=17 71.4 vs 312 s（4.4×）；124f 588.8 vs 2658.6 s（4.5×）。
- **tile/chunk 影響**：ComfyUI 的 `tile_size=256`/`tile_overlap_min=64` 由 plan 決定（示例：512×768 → y 2 tiles（overlap 128）/x 3 tiles（overlap 128）= 6 tiles；1344×768 → 7×4=28 tiles）；每 chunk 17f 是 clip_length。1344×768 124f 是 8 chunks × 28 tiles → 563 s，所以 **tile 數 ~ 時間線性**；若將 chunk 由 17 降到 5 或將 tile_size 加大可減少時間但會改 parity 語意（clip_length=17/token_drop=3 與 tile_size=256 是 checkpoint 的訓練語意，不建議改）。**未**測試其他 tile/chunk 設定，因為 reference 的 `split_tiles`/`encode_temporal` 是固定超參數。
- `load()` 0.26 s、`stage()` 0.09 s（f32 weights 721 MB 上傳，另 pinned staging 32 MiB）；每次 encode 固定成本 ~0.35 s。

### 4.2 記憶體（device）

| 項目 | Bytes |
|---|---|
| weights device（f32 upcast）；`device_weights_bytes()` | **721,351,744**（0.69 GiB） |
| `plan_memory_bytes(17,256,256)` | 2,180,969,536（2.03 GiB；weights + worst tile activations×2.5 + 32MiB pinned） |
| 實際 device in-use（stage 後 idle） | 754,906,176（0.72 GiB，weights + pinned） |
| 實測 VRAM peak（xpu-smi，oneDNN 快路） | **8,397 MiB**（512×768 17f，after lifetime free）；**8,194 MiB**（1344×768 17f，after lifetime free）；before lifetime free 為 18,512/18,830 MiB；皆 <24 GB ✓ |

- 18.5 GiB 是 oneDNN scratchpad + tile 中間 activation（原 prototype 每個 tile 把所有中間 buffer 留到 tile 結束才 free）；本階段加了 **per-layer lifetime free**（`TileCtx::free_ptr`：norm1/conv1/norm2 等用完即 free、shortcut、downsample 前一個 buffer、norm_out/conv_out 的前一個 buffer；GN stats 也 free）→ 1344×768 17f VRAM peak 18.8 → **8.2 GiB**、512×768 17f 18.5 → **8.4 GiB**（無 lifetime free 前的數字是 18.5 GiB）。
- 512×768 17f 二次量（lifetime free 後）32.05 s / relL2 5.63e-5、VRAM 8,397 MiB（與 29.85 s 那次同級，差別是機器狀態/CPU 競爭）。
- 無 VRAM overcommit；B70 31 GB RAM 足夠（host 端：動態輸出 vector + 輸入 ~1.5 GB for 1344×768 124f；driver RSS 2.6 GB）。owner 容器未受影響（xpu-smi idle 回 415–648 MiB）。

### 4.3 1344×768 parity（T=17 與 124f ref 影片）

- T=17（1 chunk、28 tiles）：XPU 70.3–74.0 s、gold 312.1 s；out `[24,2,84,48]`；**relL2 6.47e-5、maxabs 9.8e-3、cos 0.9999999979** ✓
- 124×1344×768（8 chunks、28 tiles/chunk）：XPU 563.2 s（final build 二次量 588.8 s）、gold 2658.6 s；out `[24,37,84,48]`；**relL2 7.09e-5、maxabs 4.1e-2、cos 0.9999999975** ✓（finite）
- 註：`p14_make_input.py` 的合成輸入依 T 正規化時間軸（`tt=linspace(0,1,T)`），所以 17f 與 124f 的 clips 並非「同一段的前 17 幀」；兩者各自對自己的 gold 比對。

---

## 5. 整合/交接

### 5.1 API（不變；v0.2.0 補少量 accessor）

```cpp
#include "video_vae_encode_xpu.hpp"
xpu_vae::VideoVaeEncoderXpu enc;
std::string err;
enc.load("/path/minimax_h3_video_vae_fp16.safetensors", &err);   // 也可直接吃 owner fp16 ckpt（host 端 cast f32）
sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
enc.stage(q, xpu_vae::ComputeDType::F32, &err);                   // pinned staging + single device copy
// [3,T,H,W] f32 in [-1,1] 在 host；內部會 normalize、chunk、token_drop、tile/feather、latent norm
std::vector<float> latent; int32_t c,t,h,w;
enc.encode_video_f32(host_rgb_ncthw, frames, H, W, latent, c, t, h, w, &err);
// 單 tile / 單 chunk 對照用：
enc.encode_fcn3d_direct_f32(host_norm_or_neg11, frames, H, W, /*neg1_1*/true, /*tiling*/true,
                            /*latent_norm*/true, out, c, t, h, w, &err);
enc.release();  // 或 destructor 自動
```

- 新增：`size_t device_bytes_in_use() const noexcept;`、`size_t device_weights_bytes() const noexcept;`；`EncoderSchema` 多 `spatial_downsample_factor`/`temporal_downsample_factor`/`out_channels`/`level_max_blk`/`group_norm_groups`/`group_norm_eps` 欄位（都是 alias/新增，不影響舊用法）。
- 執行期環境開關（debug）：`P14_NO_ONEDNN=1`（強制 SYCL 參考 kernel）、`P14_NO_TILING=1`、`P14_DUMP_DIR=<dir>`（dump 每層）、`P14_DEBUG=1`（stderr 維度）。
- **權重路徑需求**：任何含 `encoder.*`（`encoder.conv_in.weight/bias`、`encoder.down.{l}.block.{b}.{norm1,norm2,conv1,conv2,nin_shortcut}`、`encoder.down.{l}.downsample.conv.*`、`encoder.norm_out.*`、`encoder.conv_out.*`）＋`quant_conv.weight/bias`＋`latents_mean`/`latents_std` 的 safetensors（F16/BF16/F32/F64 皆可，`read_f32` 轉 f32）；H3 的 `minimax_h3_video_vae_fp16.safetensors` 可直接吃（`load()` 會 reject int4/fp4/nf4/awq/gptq keys）。**不能**吃 int8_convrot 的 quantized VAE（會被 reject，符合 xuan 政策）。
- **fallback**：若 oneDNN primitive 建不出（例 64×64 等小 shape）、或 layout 非 plain → 自動 fallback SYCL 參考 kernel（結果仍正確，速度慢 ~15×）；`P14_NO_ONEDNN=1` 可完全停用 oneDNN。未接回 p8/p9 前，現有 T2VA/FL2VA/Ref2VA 預設路徑不變（owner ComfyUI VAE encode 仍是原路徑，未被本階段呼叫）。

### 5.2 實測呼叫 / driver

```bash
# XPU
/tmp/xuan-xpu-p14/build/p14_driver encode \
  --ckpt /tmp/xuan-xpu-p14/data/vae_encoder_f32.safetensors \
  --in in.bin --t 17 --h 512 --w 768 --out out.bin
# 環境變數 P14_NO_ONEDNN=1 可比對 naive SYCL kernel；P14_NO_TILING=1 可 untile debug
# gold (CPU) — 只讀 vendor
cd /home/imbelliz/h3-intel/vendor/ComfyUI && PYTHONPATH=. ~/h3-intel/.venv-xpu/bin/python \
  /tmp/xuan-xpu-p14/work/p14_gold.py encode gold.npz --t 17 --h 512 --w 768 --seed 1
# compare
python p14_compare.py out.bin gold.npz cmp.npy
```

### 5.2.1 呼叫生命週期測試（standalone）

`t_repeat`（B70 臨時測）：同一個 `VideoVaeEncoderXpu` stage 後連續 `encode_video_f32` 3 次（T=17、64×64、全 0.1 輸入）→ 每次 out `[24,2,4,4]`、first=0.386672 相同（可重複）；`load()`→`stage()` 後再次 `load()+stage()`（reload+restage）→ 同結果、`device_bytes_in_use()`=754,906,176；`release()` 正常。→ API 生命週期（多次 encode、reload、release）可用。

### 5.3 未做 / 下一步

1. **1344×768 124f parity**：gold CPU 執行中（~80 min）；完成後填 §3.4 與 parity_summary.json（預期 relL2 ~6e-5 級，與 512×768 同級）。
2. **p8/p9 呼叫端接入**：用 `xpu/phase14/` 的 driver 為藍本，把 `encode_video_f32` 接到 keyframe/ref encode（目前仍呼叫 owner ComfyUI VAE）；建議先以 feature flag 開關、保留 fallback，並用本報告 parity 數據做 regression。
3. **速度**：最大成本仍在 conv（oneDNN `ncdhw` plain layout + 272/1344 的 tiling）；下一步改用 oneDNN blocked layout（dhwc16）或 channels-last 權重重排、BF16/F16 compute（`ComputeDType` 目前只是接受、kernels 全 f32），以及把 `run_conv` 的 padded-buffer 配置改成 per-tile arena（省 alloc/free 次數）。
4. **tile/chunk 設定影響**：本階段只測 reference 固定值（tile_size 256 / overlap 64 / clip 17 / token_drop 3）；沒測其他值（因會改 parity 語意）。若需求允許，可做 tile_size 384/512（減少 tiles 數）的 benchmark。
5. **oneDNN 小 shape fallback**：可針對小 shape 走 naive kernel（已自動）或加 dense 小 conv 特化；不影響正確性。

---

## 6. 限制 / 已知問題

- `vae` 的 `token_drop`/`clip_length` 語意：gold harness 明確使用 `clip_length=17, token_drop=3, tokens_chunk_size=5`（vendor `__init__` default 已是；`load_state_dict` 不會改）。
- 我最初懷疑 vendor `encode_temporal` 第 829 行 `z[:, :, :-self.token_drop]` 是 unary minus（step=-3）→ `ValueError`；**重測後確認在 CPython 3.12.3 是 stop-based 正確語意**（`z[:, :, :-3]` 少 3 個 token），**vendor 未改**，gold 用 vendor 原版；`vendor_check` 證明 vendor 原版與 stop-based 表達式 max_abs_diff 0.0。（早期 ValueError 是 v1 stub 環境的誤判，非 vendor bug，已在報告更正。）
- 單幀 T=1 的 reference `autopad="causal_zero"`（`Conv3d.forward(..., autopad=...)`）只有在真 `comfy.ops.disable_weight_init` 才有；我們 gold 用真 `comfy.ops`（唯讀 import）而**沒有**用 stub 的 `torch.nn.Conv3d`，所以 gold 是 vendor 真實語意。XPU 的單幀等價：front pad `k_t−1` 且只有最後 temporal tap 有效（kernel 的 `it>=0` guard）。
- `p14_gold.py` 需 `cd /home/imbelliz/h3-intel/vendor/ComfyUI` 或 `PYTHONPATH` 才 import `comfy`（唯讀）。
- gold 的 `layers` 模式與 `encode` 路徑共用 vendor forward hooks，但 hook 的 layer 命名/內容（`norm1` hook 是 norm 的輸出、`conv1` 是 conv 的輸出）與我們 dump 的 `norm1_silu`/`conv1` 有 label 差異；逐層 parity 用 block 輸出（`down.l.block.b`）比對為準。
- oneDNN 快路有機器碼（Arc B70）依賴；`libdnnl.so` 來自 `/opt/intel/oneapi/dnnl/2026.1`，build 需 rpath（已寫入 build script）。
- 沒有動 owner venv / `~/h3-intel` / 系統套件 / owner 容器（`docker ps` 皆 healthy）；沒有 poweroff/reboot。
- **GPU 事故（已回報、已修）**：06:19:23 我們自己的 `p14_driver`（1843274）在 tiled-blend 修改中途 **host segfault**（我的 bug：`std::move(tiles[idx])` 之後仍用 moved-from 的 `tiles[lidx]` 做 left blend → nullptr deref；p14_quick.sh 17x272x64 那次「Segmentation fault」）。該 process 在 GPU kernels in flight 時死亡 → xe driver 於 06:19:24 做 **GPU engine reset**（ccs/bcs，dmesg 有 `Engine reset`/`Fault response`；**非** Oops、無 kernel BUG、無 zombie）。我已立即改為 copy（`std::vector<float> tile = tiles[idx]`）並重建；之後全部 run（06:19:30 以後）dmesg 無任何 xe error。B70 一直開機、owner 容器 healthy、xpu-smi 回 415–648 MiB idle。**另**：04:49:19 有一個 **在我 session 開始前（05:02 前）** 的 xe coredump + engine reset（不是本階段造成的），05:51:33 coredump 被刪除；本階段沒有再做 poweroff/reboot。
- 事後檢查：dmesg 06:19:30 之後 `xe 0000:03:00.0` 0 行；`ps` 無 zombie；`docker ps` 全部 healthy；xpu-smi GPU Utilization 0%、GPU Memory Used 415–648 MiB。

---

## 7. 清理與可重現

- **已清**：B70 `/tmp/xuan-xpu-p14`（11 GB，含 f32 ckpt 721 MB、gold npz、input .bin、build、tools、dump）已於最後刪除（`rm -rf /tmp/xuan-xpu-p14`）；我們啟動的 process 全部結束（`pgrep` 無 p14_driver/p14_gold）；B70 無 zombie、`docker ps` 全部 healthy、xpu-smi GPU idle 415 MiB、owner 容器未動。**`xpu/phase14/` 與 `samples/p14_vae_encode/` 是唯一的產物**（重跑可用 §7 指令重建 B70 的 /tmp 檔）。
- workspace `xpu/phase14/`、`samples/p14_vae_encode/`、本報告為本階段產物；無 git commit（working tree 保留）。
- 重現指令：
```bash
# 1) f32 ckpt
~/h3-intel/.venv-xpu/bin/python /tmp/xuan-xpu-p14/work/p14_build_data.py
# 2) build
bash /tmp/xuan-xpu-p14/tools/p14_build.sh
# 3) input + gold + XPU + compare
~/h3-intel/.venv-xpu/bin/python /tmp/xuan-xpu-p14/work/p14_make_input.py video 17 512 768 1 /tmp/xuan-xpu-p14/data/in_17x512x768.bin
cd /home/imbelliz/h3-intel/vendor/ComfyUI && PYTHONPATH=. ~/h3-intel/.venv-xpu/bin/python /tmp/xuan-xpu-p14/work/p14_gold.py encode /tmp/xuan-xpu-p14/data/gold_17x512x768.npz --t 17 --h 512 --w 768 --seed 1
/tmp/xuan-xpu-p14/build/p14_driver encode --ckpt /tmp/xuan-xpu-p14/data/vae_encoder_f32.safetensors \
  --in /tmp/xuan-xpu-p14/data/in_17x512x768.bin --t 17 --h 512 --w 768 --out /tmp/xuan-xpu-p14/data/xpu_17x512x768.bin
~/h3-intel/.venv-xpu/bin/python /tmp/xuan-xpu-p14/work/p14_compare.py /tmp/xuan-xpu-p14/data/xpu_17x512x768.bin /tmp/xuan-xpu-p14/data/gold_17x512x768.npz /tmp/xuan-xpu-p14/data/cmp.npy
```

---

## 8. 參考

- `XPU_PORT_POC.md` … `XPU_PORT_PHASE13.md`；外鄉人 `xpu-video-vae-encode/DESIGN.md`、`BUILD.md`（本階段已在 `xpu/phase14/xpu-video-vae-encode/` 保留原檔，未改 DESIGN/BUILD；實作更動見本報告 §2）。
- `samples/p14_vae_encode/parity_summary.json`、`timing_summary.json`、`README.md`。
