# XPU 第五十階段：DiT layer-0 prologue divergence 根因、owner gold T2VA parity 修復與 audio 分析（Phase 50，item 143）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）· B70 `/tmp/xuan-xpu-p50`（= `cp -a /tmp/xuan-xpu-p49`；**保留供核對**）
前置：`XPU_PORT_PHASE49.md`（item 141；TE/tokenizer/mrope parity PASS；owner gold mini T2VA E2E NOT MET：video relL2 1.08 / audio 1.00 / final latent video 1.09（cos 0.23）；layer-0 prologue relL2 1.08，DiT math untouched）。

**本階段一句話**：在 B70 `/tmp/xuan-xpu-p50`（**沒有動 bot-2、沒有 commit、沒有改 owner venv/`~/h3-intel`/系統套件、沒有停/重啟 owner 容器**）嚴格隔離 layer-0 prologue 的差異：**我們自己的 ABC probe（`p13b_forward_fp` + 真 RoPE + gold `packed_h` 作輸入）在 layer 0 與 gold `attn_in` 逐區 relL2 0.0000199（text 0.0 / audio 3.9e-5 / video 0.0，整體 rms 0.34880114 vs gold 0.34880112）**，逐層 relL2 L0 0.000859 / L1 0.000809 / L10 0.00233 / L20 0.00321 / L30 0.0154 / L40 0.0607 / L49 0.0822，video velocity relL2 0.0433；**證明 DiT layer-0 prologue 的 AdaLN modulation（shift/scale/gate）、RMSNorm、qk-norm+RoPE、attention、residual gate、MLP 全部與 gold 對齊，Phase 49 的 1.08 不是 DiT 數學錯**。Phase 49 的「layer-0 prologue 1.08」有兩個來源：(a) Phase 49 的 `xpdump`（`/tmp/p49tmp/xpdump/xp13b_*.bf16`）是 **no-rope probe（cos=1,sin=0）**，卻拿來跟 **rope-on 的 gold guider dump** 比較（同一個 no-rope probe 與 no-rope gold block-0 的 relL2 僅 0.0008）；(b) Phase 49 報告的 20:00 CLI E2E 用的是 **ABI F1 之前的 CLI build**（`dit_adapter.cpp` 在 21:04 才把 `p6_embed_batch(kind 2)`／`p6_upload` 的輸入改成 raw bf16 bit stream，helpers `bf16_rne_bits`/`bf16_bits_to_f32`；p49 21:06 重編的 `xpu_cli_runner` 已含此修復），該舊 build 的 packed conditioning 被 byte-scramble（text `[0,v0,0,v1…]`、device rows 7–13 全零、audio embeds 位移 +7 rows、多數 video rows 流失）→ prologue 1.08。**新的 gated CLI T2VA（F1 之後；`/tmp/xuan-xpu-p50_out/cli_t2va`，md5 video_pixels `81c83b4d…` ＝ p49 21:08 `cli_t2va_s42_abi` run 逐位元相同）：video pixels relL2 0.0387（cos 0.9994、rms 0.2582/0.2623、finite）、video velocity 0.0347（cos 0.9994）、final latent video 0.0351（cos 0.9994、maxabs 0.209）；Phase 49 報告的 1.08 是 stale 數字，owner gold T2VA E2E 的 video 目標已 MET（<5e-2）**。**audio 仍是第二個缺口**：final latent audio relL2 0.543（cos 0.870）、audio velocity 0.7648、audio PCM relL2 0.6688（cos 0.8683、rms ours 0.0162 / gold 0.0386）；**gold guider path 是 `audio_scale=4.0`（`shift/audio_shift=12/3`，sampler 設了 `latent_shapes` 後 `model.audio_scale()`=4.0）**，`MiniMaxH3Model.forward` 會把音訊乘 carry（`sigma_a/sigma_v`，σ=1 時 =1）並把輸出速度做 `(1−scale)·audio_src·carry + (1+(scale−1)·σ_a)·out[1]` 再合併（`process_latent_out` 再除 4）；**NIMNIM p49b patch 套到我們 `xpu_pipeline.cpp` 逐字套用後 audio 反而變差**（final latent audio 3.55、velocity audio 5.00、PCM 0.989），因此**已從 p50 tree revert、p49b 列為實驗（未採用）；audio 幾何是第二個（未解）bug，列 Phase 51**。**host（p50 tree，build_host50/build_real50/build_sycl50）**：ctest **23/23**、real-modules ctest **24/24**、dit adapter **432/432**（p49 416 + ABI fake-runtime asserts）、real adapters **39/39**、CLI runner **78/78**、stages **117/117**；SYCL build `xpu_cli_runner` rc 0（`P6DIT_USE_P13B_FP=1`、`libp13bdit.so` md5 `474a91fc…`）。**gated GPU（全部 PASS，0 事故，resets 1→1、Oops 0→0、zombies 0→0、healthy 3、rc=0）**：`cli_t2va_s42_p50`（F1-only CLI，run=126,941 ms、mux=67,128 ms、stage_ms [38923, 6350]）、`cli_t2va_s42_p49b`（p49b trial）。**整體狀態：B70 保持開機、GPU idle、owner 容器 healthy、0 zombie、dmesg Engine reset 1（baseline 1）、Oops 0。**

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **Snapshot / 基準** | B70 `/tmp/xuan-xpu-p50` = `cp -a /tmp/xuan-xpu-p49`（p49 樹已含 21:01–21:04 的 47-review-adapter ABI 修復：`dit_adapter.cpp` md5 `0b842a52…`、`test_p43_dit_adapter.cpp` 21:01 的 fake-runtime bf16 ABI asserts）。本階段新建 `build_host50`、`build_real50`、`build_sycl50`（CMake cache 是絕對路徑，copied build dirs 指回 p49，所以重新 configure）。p50 tree 的 `xpu-pipeline/src/xpu_pipeline.cpp` md5 `582a4dd1…`（= p49 tree；p49b 實驗已復原）、`dit_adapter.cpp` `0b842a52…`（含 F1/F3）、p6build `libp13bdit.so` `474a91fc…`（`/tmp/xuan-xpu-p49_p6build/build/`，未動）。**沒有 commit**。 |
| **modulation 假設（外鄉人 root cause #1）→ 排除** | 用 owner gold guider 路徑（含 rope、audio_scale=4；`torch.set_grad_enabled(False)`；hook `dm.blocks[0].adaln_proj` 與 `blk.attn` 的 pre-hook）取得 gold shift/scale/gate 表（6 個 [3,5376]；M=1、tag video/text/audio）；與我們 `p6_stage_qkv` dump 的 `mod6` 比對前先修了我自己 probe 的 buffer bug（`p6_stage_qkv` 以 **bf16 bytes** 寫 `out_mod6`，我當 f32 讀 → 假 garbage；用 `uint16→f32` 解碼後表對表 relL2 全部 **0.0014–0.0018**、maxabs ≤0.004 = **bf16 捨入底**；mean：gold `mod1`（scale_msa）−0.8344/−0.4379/−0.6794 與我們相符）。另由 checkpoint f16 `[96768,8]` weight/bias，依我們 kernel 的 slicing（`n=(tag*6+chunk)*H+col`、bf16 RNE W/bias、f32 累加、split6 `raw[(r*6+c)*H+col]`、`r=m*3+tag`、`t_emb`=`adaln_t_table` lerp at t=0→row0、無 silu）**重建 18 個 (chunk,tag) 表，與 gold 表 relL2 全部 0.0013–0.0018** → `adaln_linear_f16`/`adaln_split6`/te 表的權重切片順序、前置 activation、weight index、shape、offset **全部正確**；modulation 不是差異來源（與 NIMNIM 的 hook-collision 說明一致）。**不改 AdaLN 數學**。 |
| **layer-0 prologue 隔離（我們 fp path、真 RoPE、gold packed_h 輸入）** | `p50_full_probe.py`：以 ctypes 呼叫 `p13b_open`/`p6_reset(S=37,M=3)`/`p6_upload(seg [text|audio|video] mod_row 1/2/0, tvals [0,0.999,1.0], cosf/sinf from rope.inv_freq × 我的 p6_rope_positions 復刻)`/`p13b_forward_fp`（`P13B_DUMP_DIR`），`x` = gold `xp_gold_packed_h.npy`（bf16 bits）。**prologue vs gold `attn_in`：整體 relL2 1.985e-5、cos 0.9999999998、rms 0.34880114/0.34880112（shape 37×5376）；text 0.0、audio 3.87e-5、video 0.0**（Phase 49 為 1.0795）。qkv_pre vs gold qkv（no-rope gold 的 `qkv_proj(h1)`）relL2 1e-4；attn 與 f64 softmax 手算 relL2 1.7e-3。逐層 relL2（vs `/tmp/p49tmp/golddump/xp_gold_after_blk{i}.npy`）：**L0 0.000859（rms 153.8/153.8）、L1 0.000809（468.5/468.6）、L10 0.00233、L20 0.00321、L30 0.01545、L40 0.06072、L49 0.08223（7067.9/7081.0）**；our out_v vs gold final_v 0.0433（rms 1.307/1.302）、out_a 0.8003。**結論：DiT fp path 本身與 gold 在 layer 0 一致到 bf16 底；no-rope 舊 dump 的 0.128 只是「no-rope vs rope」的差。** |
| **Phase 49 數字 stale 之來源（F1 ABI）** | p49 21:04 的 `dit_adapter.cpp` F1 修復（helpers `bf16_rne_bits` / `bf16_bits_to_f32`；`text_rows`→`std::vector<uint16_t>`、`x`、embed outputs `vout/aout/tout/cout` 皆改 `uint16_t` bf16 bits；kind 0/1 inputs 仍 f32）正是 Phase 47 review F1-CRITICAL 的內容；p49 的 20:00 CLI E2E build 是修復前的（`cli_t2va_s42`、`cli_t2va_s42_lat`、`cli_t2va_s42_dump` 的 video_pixels md5 `477b8dce…`），p49 21:06 重編的 `xpu_cli_runner` 在 21:08 的 `cli_t2va_s42_abi` run 已得 video_pixels md5 `81c83b4d…`（= 本階段新 run 逐位元相同）但報告引用了舊數字。**新 gated CLI 數字（F1-only）**：video pixels 0.0387 / velocity video 0.0347 / final latent video 0.0351（cos 0.9994、maxabs 0.209、finite）；audio note 見下。 |
| **audio 幾何 / velocity（第二個 bug，未解）** | gold guider path：sampler `latent_shapes` 設定後 `model.audio_scale()` = `shift/audio_shift` = **4.0**（`ModelSamplingAV`）；`MiniMaxH3Model.forward` 在 scale≠1 時做 `audio_src*carry`（`carry=time_shift_sigma(σ,12,3)/σ`，σ=1→1）與輸出速度 `(1−scale)·audio_src·carry + (1+(scale−1)·σ_a)·out[1]`，`process_latent_out` 再把 audio 除 4。我們 CLI（F1-only）的 audio：final latent 0.543（cos 0.870、rms 0.1808/0.1647）、velocity 0.765（cos 0.805）、PCM 0.669（cos 0.868、rms 0.0162/0.0386）；我們的 DiT audio raw velocity 與 gold 對應 raw（`(vp_packed+3·ia)/4`）rel 1.31（cos 0.41），且 probe 的 `out_a` 與 CLI 的 audio velocity mapping 也對不上（cos 0.74）→ audio 不是單一 scale 可修，仍是 Phase 51（詳見 §2.4.1 的 denoised 推導：gold 回傳的 final audio latent = `ia + raw_gold`，σ=1 時 audio_scale 抵銷、不需要 p49b）。**p49b trial**（NIMNIM 的 `xpu_pipeline.cpp` audio_scale recombination，adapted 到 p50 tree）gated 跑過：**audio 變差**（final latent audio 3.55、velocity 5.00、PCM 0.989、rms_ours 0.723 vs 0.165）→ **patch 已 revert、p49b 列實驗**；音訊幾何/velocity/sign 需要下一階段再分析（見 §3）。 |
| **Host 驗證（p50 tree，CPU-only）** | `build_host50` configure rc 0 / build rc 0（`build_host50.txt`）；`ctest` **23/23**；`build_real50`（`-DXPU_PIPELINE_USE_REAL_MODULES=ON`）configure/build rc 0、`ctest` **24/24**；`xpu_p43_dit_adapter_test` **432/432**（p49 的 fake-runtime ABI 更新後 assertions 416→432）、`xpu_p43_real_adapters_test` **39/39**、`xpu_cli_runner_test` **78/78**、`xpu_pipeline_stages_test` **117/117**；`build_sycl50`（icpx -fsycl，`-DXPU_P13BDIT_LIB=/tmp/xuan-xpu-p49_p6build/build/libp13bdit.so`、`-DXPU_CLI_USE_REAL_MODULES=ON`）configure/build rc 0，`xpu_dit_p6_sycl_runtime` flags 含 `-DP6DIT_USE_P13B_FP=1`、`ldd` 見 libp13bdit.so/libsycl.so.9/libdnnl.so.3。 |
| **Gated GPU（全部 PASS，0 事故）** | 每個 run 前後 pre/post gate：resets 1→1、Oops 0→0、zombies 0→0、healthy 3、rc=0。`cli_t2va_s42_p50`（p49 SYCL CLI 二進位、F1 後 build；`--use-real-modules`、64×64、frames 8、seed42、steps 1、cfg 1、`--te-max-seq-len 256`、`--seed-initial-latent`、dumps；timeout 420；run=126,941 ms / mux=67,128 ms）；`cli_t2va_s42_p49b`（p50 SYCL build + adapted p49b；run 同格式，同樣 PASS）。每次 run 前後 `sudo -n xpu-smi stats -d 0` GPU 記憶 idle 228 MiB；host RAM 在 gate 前後正常（free 30 GB available）。 |
| **B70 狀態** | 開始 21:44 UTC：uptime 2 days 5:04、GPU idle 228 MiB、owner 容器 healthy、zombie 0、dmesg Engine reset 1（baseline）。結束（見 §5）：uptime 連續增加（無 reboot）、GPU idle 228 MiB、owner 容器 healthy（3）、zombie 0、dmesg Engine reset **1（全程 1→1）**、Oops 0。沒有停/重啟 owner 容器；沒有改 owner venv / `~/h3-intel` / 系統套件。 |
| **交付物** | `XPU_PORT_PHASE50.md`（本檔）、`xpu/phase50/patches/`（NIMNIM 的 `p49a_dit_adapter_bf16_abi.patch`、`p49a_test_fake_runtime.patch`、`p49b_audio_scale_carry_OPTIONAL.patch`、`P49_PROLOGUE_ROOT_CAUSE.md` 參考 + **本階段 adapted patch `p50_xpu_pipeline_audio_scale.patch`**（未採用之 p49b trial，記錄用））、`samples/p50_dit_prologue/{logs,results,results_gold}/`（logs：ctest/unit tests、gated CLI run 前後、`p50_full_probe.py`/`p50_full_cmp.py`/`p50_cli_cmp.py`/`p50_goldk.py`；results：layer/prologue JSON、CLI 比較 JSON；results_gold：gold guider 路徑的 `packed_h`、`norm1`、`attn_in`、`mod0..5` npy）。**沒有 commit。** |

---

## 1. Snapshot 與基準

- B70：`cp -a /tmp/xuan-xpu-p49 /tmp/xuan-xpu-p50`（755 MB；p49 樹 = p48 tree + p49 patches；**p50 樹已含 p49 21:01–21:04 的 adapter ABI F1/F3 修復與 fake-runtime ABI 測試更新**）。另建 `/tmp/xuan-xpu-p50_logs`、`/tmp/xuan-xpu-p50_out`、`/tmp/xuan-xpu-p50_tmp`。`/tmp/xuan-xpu-p49`、`/tmp/xuan-xpu-p48`、`/tmp/xuan-xpu-p47`、`/tmp/xuan-xpu-p46` 均未動。
- 新 build 目錄（copied build dirs 的 CMakeCache 是絕對路徑，指回 p49，所以重新 configure）：`/tmp/xuan-xpu-p50/xpu-superbuild/build_host50`（`-DXPU_BUILD_SYCL=OFF -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON -DXPU_VAE_USE_ONEDNN=OFF`）、`build_real50`（+`-DXPU_PIPELINE_USE_REAL_MODULES=ON`）、`build_sycl50`（`-DXPU_BUILD_SYCL=ON -DXPU_PIPELINE_USE_REAL_MODULES=ON -DXPU_CLI_USE_REAL_MODULES=ON -DXPU_P13BDIT_LIB=/tmp/xuan-xpu-p49_p6build/build/libp13bdit.so -DCMAKE_CXX_COMPILER=icpx -DCMAKE_CXX_FLAGS=-fno-strict-aliasing -DXPU_VAE_USE_ONEDNN=OFF`）。
- p50 tree 中被本階段動過/改回的檔案：`xpu-pipeline/src/xpu_pipeline.cpp`（套 p49b → 量測 → **revert**，回 md5 `582a4dd1…` = p49 tree 檔）；其餘 p50 tree 檔案 = p49 tree 原樣（`dit_adapter.cpp` `0b842a52…`、`test_p43_dit_adapter.cpp` 21:01（fake ABI asserts）、`xpu_pipeline.cpp` 含 Phase 47 review F4/F5 等）。
- 沒改：`p6_dit.cpp`/`p13b_dit.cpp`/`p5_dit_run.cpp`/`adaln_xpu.cpp`/`libp13bdit.so`（md5 `474a91fc…`）、TE/VAE、owner vendor/venv/模型。
- 本階段產出的金標參考（owner venv 唯讀）：gold guider path（`p50_goldk.py`，hook `dm.blocks[0].adaln_proj`/`norm1`/`attn`/`_embed_and_pack`）存 `samples/p50_dit_prologue/results_gold/`：`p50_goldk_{packed_h,norm1,attn_in,mod0..5}.npy`，以及 Phase 49 既有 `/tmp/p49tmp/golddump/`（`xp_gold_after_blk{0,1,10,20,30,40,49}`、`xp_gold_l0_*`、`xp_gold_final_{v,a}` 等）。
- p50 tree 的 `samples`/工作樹 repo 註記：repo（`xuan-xpu-port`）只有報告/patches/samples 與 `xpu/src`，超樹源在 B70 snapshots；本階段 deliverable 放 `xpu/phase50/…`、`samples/p50_dit_prologue/…`、`XPU_PORT_PHASE50.md`，**沒有 commit**。

---

## 2. 本階段做的

### 2.1 modulation / AdaLN（驗證，不改）
- 以 owner guider 路徑（真實 gold：rope on、`audio_scale=4.0`）hook `dm.blocks[0].adaln_proj` 拿 gold shift/scale/gate（6×[3,5376]），另 hook `blk.norm1`/`blk.attn` pre-hook 拿 gold `norm1`、`attn_in`。gold 的 `norm1` rms 0.9500、`attn_in` rms 0.3488。
- `p6_stage_qkv`（`/tmp/xuan-xpu-p49_p6build/build/libp13bdit.so`）dump 出 `mod6`；**我第一版把 `out_mod6` 當 `float32` 陣列；它是 bf16 bytes（`memcpy` 到 `out_mod6 + i*M*3*HIDDEN*2`）→ 重新以 `uint16→f32` 解碼後**：我們 mod6 表 vs gold 表 relL2 = 0.0013–0.0018（maxabs ≤0.004），18 個 (chunk,tag) 全對齊（chunk 順序：shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp；tag：0 video, 1 text, 2 audio；`mod_row = t_row*3+tag`；M=3 → tvals `[0, 0.999, 1.0]`，t_row(0)=0）。mean 例：gold scale_msa tag0/1/2 = −0.8344/−0.4379/−0.6794，我們相同。
- 由 checkpoint 的 `blocks.0.adaln_proj.linear.weight`（f16 [96768,8]）/`bias`（f16）依我們 kernel 的 slicing（`out[m*N+n]`；`n=(tag*6+chunk)*H+col`；W/b 先 f16→f32→RNE bf16；f32 累加；`adaln_split6` 讀 `raw[(r*6+c)*H+col]`、`r=m*3+tag`；`t_emb`=`adaln_t_table` 在 t=0 的 `tbl[0]`，無 silu）**重建 18 個表 → 與 gold 表 relL2 全部 0.0013–0.0018**。→ `adaln_linear_f16` / `adaln_split6` / te 表：權重切片順序、前置 activation、weight index、shape、offset 都對。
- （NIMNIM 的 root cause 報告指出外鄉人的 2.3× 是 Phase 13 hook collision artifact：`attn_pre` 也掛在 `blk.mlp` 被覆寫成 MLP input。本階段數值獨立驗證：modulation 是對的。）

### 2.2 layer-0 prologue 隔離（no-rope vs rope；真 gold 比對）
- `p50_gold_attn3/4/5.py`：`torch` CPU 上跑 gold `dm.blocks[0]`（t_emb from `adaln_t_table` lerp at t=0；seg `[(0,7,1),(7,17,2),(17,37,0)]`；無 rope）→ `attn_in` 與 gold guider dump 的 `xp_gold_l0_attn_in.npy` relL2 2e-7；`attn_out` 與 `xp_gold_l0_attn_out.npy` rel 0.47；`blk_out` 與 saved `xp_gold_after_blk0.npy` rel 0.128。→ **saved gold dump 是 rope-on（guider）路徑；no-rope 重算 block 0 與它差 0.128**（0.128 恰是 Phase 49 報告「layer 0 after_blk0 1.169」 vs 0.0009 之間的差；Phase 49 的 xpdump 是 no-rope probe）。
- `p50_full_probe.py`：`p13b_forward_fp`（fp path）以 gold `packed_h` 當輸入，**真 RoPE**（`rope.inv_freq` f32 [16]；replicate `p6_rope_positions`：text pos i、audio `(text_len+tt, 0, w_low/w_high)` per channel、video `t_grid=cursor+cumsum(5/3*[1,4,4,4,4][k%5])`、h/w `axis_from_sqrt_area` = `(k*(ratio/n)+(1-ratio)/2)*32`, ratio=1,n=2 → [0,16]；cos/sin [S,48] axis-major；`inv_freq` 讀自 safetensors header）→ `P13B_DUMP_DIR=/tmp/xuan-xpu-p50_tmp/dump_full P13B_DUMP_STAGES=0`。
- 結果：prologue vs gold `attn_in` **1.985e-5**（text 0.0、audio 3.87e-5、video 0.0；cos 0.9999999998；rms 0.34880114/0.34880112）；qkv_pre vs gold qkv rel 1e-4；manual attention vs our attn 1.7e-3；`delta1` vs gold `l0_attn_out` 0.0009；逐層 L0 0.000859 / L1 0.000809 / L10 0.00233 / L20 0.00321 / L30 0.01545 / L40 0.06072 / L49 0.08223；out_v vs gold final_v 0.0433（1.307/1.302 rms）；out_a vs gold final_a 0.8003。`samples/p50_dit_prologue/results/p50_results_layers_sync.json`。
- 結論：layer-0 prologue（norm1+mod、qk-norm+rope、attention、gate、MLP、final）在 p13b fp path **與 gold 一致到 bf16 底**；Phase 49 的 1.08 = stale 舊 CLI build（§2.3）＋ no-rope dump artifact。

### 2.3 Phase 49 報告的 1.08 從哪來（ABI F1）
- Phase 49 的 20:00 CLI T2VA（`/tmp/xuan-xpu-p49_out/cli_t2va_s42/` video_pixels md5 `477b8dce…`、latent md5 `70603c91…`）是在 **F1 修復前** 的 `xpu_cli_runner` 二進位上跑的；p49 21:04 的 `dit_adapter.cpp` 把 `p6_embed_batch(kind 2)` 與 `p6_upload` 的輸入改成 raw bf16 bit stream（`bf16_rne_bits`/`bf16_bits_to_f32`、`text_rows`/`x`/embed outputs 改 `uint16_t`），21:06 重編的 CLI 在 21:08 的 `cli_t2va_s42_abi` run 得到 video_pixels md5 `81c83b4d…`。**本階段 gated CLI run（同 shape/seed/ids，`/tmp/xuan-xpu-p50_out/cli_t2va/`）與該 21:08 run 的 video_pixels/latent 逐位元相同（md5 相同），text_embed 也與 p49 相同（md5 同）**，但與 20:00 run 完全不同（video 0.656 / latent 1.486）。
- Phase 47 review F1（NIMNIM）：adapter 餵 f32「bf16-valued」buffer 給需要 raw bf16 byte stream 的 ABI → text rows `[0,v0,0,v1,…]`（kind-2 輸入一半為零、2× 偏移）、device rows 7–13 全零、audio embeds 位移 +7 rows、video rows 部分遺失 → prologue 1.08（text 1.36 / audio 0.86 / video 0.92，與 Phase 49 的 `l0_prologue_regions` 數字一致）。p49 21:04 已修；本階段把 p49 的 `dit_adapter.cpp` 與 p49a patch 對過：p50 tree 的 `dit_adapter.cpp`（`0b842a52…`）已含 F1（`bf16_rne_bits`、`std::vector<uint16_t> text_rows/x/vout/aout/tout`）與 F3（neg CFG seg offsets）等；p49a patch（針對 p48 base）套上去得到 `c6d6743d…`，與 tree 的差異就是 F3 註解/`bf16_bits_to_f32` 等（語意相同）。**p49a 已套用，無需再 patch。**
- 新 gated CLI（F1 後）：video pixels 0.0387（cos 0.9994、maxabs 0.1619、rms 0.2582/0.2623、finite max 0.772）、video velocity 0.0347（cos 0.9994、rms 1.3228/1.3192）、final latent video 0.0351（cos 0.9994、maxabs 0.2091、rms 1.3062/1.3023）；text_embed dump 一致。
- 附註：p49 報告的「after_blk 0/1/10/20/30/40/49 relL2 ≈1.17/1.07/0.94/…」是拿 rope-on gold dump 比 no-rope xpdump；no-rope vs no-rope 只有 0.128/0.065/…（見 §2.2 的 CPU block 0 對照）。

### 2.4 Audio 幾何 / velocity（第二個 bug，未解；p49b 實驗）
- gold guider path：`sampler.sample`（`Guider_Basic.sample` → `comfy.samplers.sample`）會把 `inner_model.latent_shapes` 設為 `[video_shape, audio_shape]` → `model.audio_scale()` = `model_sampling.audio_scale` = `shift/audio_shift` = 12/3 = **4.0**（`ModelSamplingAV`，owner `gold_meta.json` `audio_scale: 4.0`；先前 p49 的 `extra_conds` 直呼是 `latent_shapes=None` → 得到 1.0 的假象）。`MiniMaxH3Model.forward`：`carry = time_shift_sigma(sigma_v,12,3)/sigma_v`（σ=1→1）；`x[1] *= carry`；回傳 `out[1] = (1−scale)·(audio_src·carry) + (1+(scale−1)·σ_a)·out[1]`；`process_latent_out` 再把 audio ×1/4（`_scale_audio_slice(latent, 1/audio_scale)`）；`process_latent_in` 對 audio ×4（latent_image=0 時跳過）。
- 我們 CLI（F1-only）的 audio：final latent audio relL2 0.543（cos 0.8699、rms 0.1808/0.1647）、velocity audio 0.7648（cos 0.8049、rms 0.1506/0.1170）、audio PCM 0.6688（cos 0.8683、rms 0.0162/0.0386）。
- **audio_scale 的實際作用（本階段釐清；見 §2.4.1）**：gold `guider.predict_noise` 回傳的是 **denoised x0**（`x − σ·v`；σ=1 單步時即最終樣本），不是速度；`sampling_function` 的 `model_sampling.calculate_denoised` 已做 `x − σ·out`，且 `process_latent_out` 把 audio 除 `audio_scale`=4。數值驗證：**`4·fa = 1.0·out1`（lstsq residual 0.0；out1 = `step0_v_packed` audio 段 rms 0.659）**。把 gold 的 `out[1] = (1−scale)·audio_src·carry + (1+(scale−1)·σ_a)·(−raw)` 代入、σ=1（carry=1、σ_a=1、audio_src=ia）：`4·fa = 4·ia + 4·raw_gold` → **`fa = ia + raw_gold`**（audio_scale 在「回傳的最終 latent」上互相抵銷；我們 pipeline 的 `x += dt·v_pred`（dt=−1）＋ adapter `aov = −oa` 恰好得到同一形式 `latent = ia + raw`，**所以 σ=1 單步不需要 p49b**）。我們的 DiT raw audio velocity（probe `out_a`，或 CLI 的 `latent − ia`）與 gold 的對應 raw（`fa − ia`）差 rel ~1.08（cos 0.17）；probe `out_a` 與 CLI 的 audio 也對不上（cos 0.74、rel 0.68），而 video 對得上（cos 0.999、rel 0.05）→ audio 的差異是 **DiT 的 raw audio velocity 本身**（audio rows 在 L49 的 state rel 0.116 vs video rows 0.063；final audio head 從 5376→32 對 state 差極度敏感：只換 audio rows 給 torch gold final layer 也是 0.799）加上 chaos/precision 放大，不是缺 audio_scale 公式。
- **p49b trial（含解釋）**：把 NIMNIM 的 `p49b_audio_scale_carry_OPTIONAL.patch` adapt 到 p50 tree 的 `xpu_pipeline.cpp`（因 F4/F5 修正 patch 不乾淨；見 `xpu/phase50/patches/p50_xpu_pipeline_audio_scale.patch`：helpers `kH3ModelAudioScale=4.0f`、`p50_audio_time_shift`、`p50_audio_scale_carry`；在 DiT call 前把 audio tail ×carry 並在 call 後還原；call 後做 `v_pred_audio = (1−scale)·audio_carry·audio_x + (1+(scale−1)·σ_a)·v_pred_audio`），重編 SYCL CLI 後 gated 跑：**audio 變差**：final latent audio 3.5531（cos 0.8699、rms 0.7230/0.1647 = 4× pre）、velocity audio 5.0042（cos 0.6363、rms 0.6528/0.1170）、audio PCM 0.9888（cos 0.1558、rms 0.0043/0.0386）；video 不變（0.0351）；p49b vs pre audio latent rel 3.0。**原因**：我們 pipeline 的 `euler_step` 直接作用在 sampler state（`x_next = x + dt·v_pred`、dt=−1；adapter 已把 audio rows 取負 `aov = −oa`），等價於把 gold 的 `denoised/4` 當成最終 latent；p49b 的重組沒有把最後的 ÷scale 補上（gold `process_latent_out` 的 audio ÷4），所以等於把 audio 放大 4×（0.1808→0.7230 ✓）。要對 σ<1 多步 parity 才需要把 carry + 重組 + 最後 ÷scale 一齊實作（現在 σ=1 單步的 net 效果是恆等）。→ **patch 已從 p50 tree revert（檔案回到 md5 `582a4dd1…`）；p49b 列實驗（σ<1 多步才需要），audio 列 Phase 51。**
- 音訊幾何備註（Phase 49 遺留）：CLI 幾何 latent_t=length/4=5 / audio_t=5，owner `temporal_shape(22)=(22,7,37)`；本階段 gold 仍按 CLI 幾何（latent_t=5、audio_t=5）比同 input。

### 2.4.1 audio_scale / denoised 的推導（xn-- 釐清，供 Phase 51 使用）
- `comfy.samplers.sampling_function`（`guider.predict_noise` 的輸出）回傳的是 `model_sampling.calculate_denoised(σ, v, x)`：對 flow 模型為 `x − σ·v`（`to_d(x,σ,denoised) = (x−denoised)/σ`；`sample_euler`: `x_next = x + d·dt`、dt=σ_next−σ → σ_next=0 時 `x_next = denoised`）。用 hook 的 `step0_v_packed`（此 denoised）與 `gold final_audio_latent` 驗證：**`4·fa = out1`（lstsq 1.0/0.0）**，rms 0.659 = 4×0.1647。
- gold：`4·fa = denoised_audio = ia − out_vendor[1]`；`out_vendor[1] = (1−scale)·ia·carry + (1+(scale−1)·σ_a)·(−raw)`；σ=1 時 carry=1、σ_a=1、scale=4 → `out_vendor[1] = −3·ia − 4·raw` → `fa = (ia + 3ia + 4raw)/4 = ia + raw`。**所以 gold 回傳的最終 audio latent 就是 `ia + raw_gold`（audio_scale 抵銷）；我們 pipeline `latent = ia − v_pred = ia − (−raw) = ia + raw_ours` 結構相同 → σ=1 單步不需要 p49b**（p49b 的 4× 放大證實了這點）。σ<1 時 `carry = time_shift_sigma(σ,12,3)/σ ≠ 1`、`out_vendor = −3·ia·carry − (1+3σ_a)·raw`，`fa = (ia − out_vendor)/4` → 多步 parity 需要 carry + 重組 + ÷scale 一齊；我們 pipeline 目前沒有，列 Phase 51。
- gold 的 raw 對照：`raw_gold = fa − ia`（rms 0.117）；我們 CLI 的 `latent − ia`（rms 0.1506）→ rel 0.765/cos 0.805；**probe（gold packed_h 輸入、真 rope、fp path）** `out_a`（unpatchify 回 latent layout [c,ch,t]）vs `raw_gold` → **rel 0.428 / cos 0.922**（video 對照：probe `out_v` vs `raw_gold_video` rel 0.0439/cos 0.9991，CLI `latent_v − iv` rel 0.0347/cos 0.9994）。→ **DiT raw audio velocity 本身就是差異點**（且 audio 比 video 更敏感）：probe 逐層 L49 的 audio rows rel 0.116（video rows 0.063）；只把 audio rows 換成 ours 的 torch-gold final layer → audio out rel 0.799（final audio head 對 state 差極敏感）；video rows 則沒放大。參考：`probe out_v` 對 `gold final_v` 0.0433、`out_a` 對 `gold final_a` 0.8003（注意 `final_v`/`final_a` 是 gold 的 denoised/÷scale 後的值，非 raw）。

### 2.5 沒改的東西
- DiT 數學/參數（`p6_dit.cpp`、`p13b_dit.cpp`、`p5_dit_run.cpp`、`adaln_xpu.cpp`、`libp13bdit.so` `474a91fc…`）未改；AdaLN 數學不改。TE/VAE/av-vd 不動。`qwen25_tokenizer`（owner vendor）只讀。`samples/` 舊資料不動。

---

## 3. Host 驗證（CPU-only；p50 tree）

| 檢查 | 指令 | 結果 |
|---|---|---|
| host configure/build50 | 見 §1；`cmake --build build_host50 -j16` | rc 0 / rc 0（log `samples/p50_dit_prologue/logs/build_host50.txt` 在 B70 `/tmp/xuan-xpu-p50_logs/`） |
| host ctest50 | `ctest` | **23/23 passed**（`ctest_host50.txt`） |
| real-modules50 | `cmake -B build_real50 -DXPU_PIPELINE_USE_REAL_MODULES=ON …` → build → ctest | rc 0 / rc 0 / **24/24 passed**（`ctest_real50.txt`） |
| dit adapter | `build_host50/xpu_pipeline_integration/xpu_p43_dit_adapter_test` | **432 assertions, 0 failed**（p49 的 fake-runtime ABI 更新後 416→432） |
| real adapters | `build_real50/xpu_pipeline_integration/xpu_p43_real_adapters_test` | **39 assertions, 0 failed** |
| CLI runner test | `build_host50/xpu_cli_runner/xpu_cli_runner_test` | **78 assertions, 0 failed** |
| pipeline stages | `build_host50/xpu_pipeline_integration/xpu_pipeline_stages_test` | **117 assertions, 0 failed** |
| SYCL configure/build（icpx） | `build_sycl50`（見 §1）→ `cmake --build … --target xpu_cli_runner` | configure rc 0 / build rc 0；`xpu_dit_p6_sycl_runtime` flags 有 `-DP6DIT_USE_P13B_FP=1`；`ldd`：libp13bdit.so `/tmp/xuan-xpu-p49_p6build/build/libp13bdit.so`、libsycl.so.9、libdnnl.so.3 |
| p50 tree 的 F1 fake-runtime ABI 測試 | `test_p43_dit_adapter.cpp`（21:01）內 `fake_upload`/`fake_embed_batch` 以 `uint16_t` bf16 bits 讀/寫、`fake_bf16_rne_bits` 等 | 432/432 passed（含 ABI regression asserts） |

**沒有執行**：owner venv 寫入、容器重啟、`~/h3-intel` 修改、任何大 shape/長片、F16。

---

## 4. Gated GPU（全部 PASS，0 事故；每次 run 都 pre/post dmesg reset/Oops/zombie/healthy/xpu-smi + timeout）

### 4.1 結果表（minimal T2VA，owner gold 同 shape/seed/token ids；w=64,h=64, frames 8 → latent_t 5、h/w 4、audio_t 5；steps 1、cfg 1、seed 42、seed-initial-latent；prompt「a cat sitting on a wooden chair」）

| run | 二進位 / 設定 | gate | 結果（vs owner gold `/tmp/xuan-xpu-p49_out/gold_t2va`） |
|---|---|---|---|
| `cli_t2va_s42_p50` | p49 SYCL CLI（含 F1，21:06 重編）`/tmp/xuan-xpu-p49/xpu-superbuild/build_sycl49/xpu_cli_runner/xpu_cli_runner`；`--use-real-modules`、`--dump-video/--dump-audio/--dump-summary/--dump-text-embed/--dump-latent`、`--te-max-seq-len 256`、timeout 420 | **PASS** resets 1→1, Oops 0→0, zombies 0→0, healthy 3, rc=0 | run=126,941 ms / mux=67,128 ms / stage_ms [38923, 6350]；outputs 與 p49 `cli_t2va_s42_abi` md5 相同（video_pixels `81c83b4d…`）；**video pixels relL2 0.0387（cos 0.9994）、video velocity 0.0347（cos 0.9994）、final latent video 0.0351（cos 0.9994、maxabs 0.2091、rms 1.3062/1.3023）；audio PCM 0.6688（cos 0.8683、rms 0.0162/0.0386）、velocity audio 0.7648（cos 0.8049）、final latent audio 0.543（cos 0.8699、rms 0.1808/0.1647）**；全部 finite（video finite max 0.77196）、text_embed 與 p49 相同 |
| `cli_t2va_s42_p49b` | p50 SYCL build（`build_sycl50/.../xpu_cli_runner`）+ adapted p49b audio_scale（見 §2.4） | **PASS** resets 1→1, Oops 0→0, zombies 0→0, healthy 3, rc=0 | video 不變（0.0351 / 0.0347）；**audio 變差**：final latent audio 3.5531（cos 0.8699）、velocity audio 5.0042（cos 0.6363）、PCM 0.9888（cos 0.1558）→ patch 已 revert，列實驗 |
| （診斷，非 GPU 格）`p50_full_probe` | ctypes `p13b_forward_fp`（`/tmp/xuan-xpu-p49_p6build/build/libp13bdit.so`），真 RoPE、gold `packed_h` 輸入；`P13B_DUMP_DIR` | 單 process（已在 gate 外小跑，GPU idle、resets 1→1） | prologue vs gold attn_in 1.985e-5（text 0.0 / audio 3.9e-5 / video 0.0）、L0 0.000859…L49 0.0822、out_v 0.0433、out_a 0.8003 |
| （診斷）`p50_goldk.py` 等 | owner venv 唯讀、CPU（NO_GPU+set_torch_device(cpu)）或 guider path; hook | — | gold guider tables（mod0..5）、norm1、attn_in、packed_h 存入 samples |

### 4.2 逐層/prologue 對照（gold vs ours；`p50_full_probe` vs `/tmp/p49tmp/golddump`）

| layer | relL2 ours vs gold | rms ours / gold |
|---|---|---|
| **l0 prologue vs gold attn_in** | **1.985e-5**（text 0.0 / audio 3.87e-5 / video 0.0） | 0.34880114 / 0.34880112 |
| 0 | 0.000859 | 153.8 / 153.8 |
| 1 | 0.000809 | 468.5 / 468.6 |
| 10 | 0.002329 | 714.7 / 714.7 |
| 20 | 0.003214 | 1358.6 / 1358.6 |
| 30 | 0.015449 | 1832.1 / 1832.1 |
| 40 | 0.060720 | 3519.9 / 3519.5 |
| 49 | 0.082225 | 7067.9 / 7081.0 |
| out_v (video velocity) | 0.0433 | 1.3070 / 1.3022 |
| out_a (audio) | 0.8003 | 0.1292 / 0.1180 |

（前後對照：Phase 49 的 `l0_prologue_vs_gold_attn_in` 1.0795、regions text 1.356 / audio 0.858 / video 0.924；`after_blk0` 1.169。樣本 JSON：`samples/p50_dit_prologue/results/p50_results_layers_sync.json`。）

### 4.3 事故 / 停止情況
- **本階段 0 事故**：無 crash / segfault / timeout / engine reset / OOM / Oops / SSH 無反應 / zombie。每次 GPU run 前後 gate：resets 1→1、Oops 0→0、zombies 0→0、healthy 3、rc=0；B70 全程開機（無 reboot）；沒有停/重啟 owner 容器、沒改 owner venv/`~/h3-intel`/系統套件。
- 一個 pip/venv 觀察：本機沒有 numpy（只有 B70 owner venv 有），所有數值計算都在 B70 的 owner venv 以唯讀方式跑（NO_GPU/CPU 或 ctypes）。
- 一次「mod6 garbage」的誤判來自我的 probe buffer 型別（bf16 bytes 當 f32 讀）；已在 §2.1 修正並記錄。
- p49b trial 的原始 patch 因 p50 tree 的 `xpu_pipeline.cpp` 含有 Phase 47 review F4/F5 修正而 `git apply --check -p1` 失敗（patch 的 base 是 `xpu/phase49/work/xpu_pipeline.cpp` md5 `94367df6…`，不是 p50 tree 的 `582a4dd1…`）；我手動 adapt（`p50_xpu_pipeline_audio_scale.patch`）後才套用，量測後 revert。**這證明 p49b 不是可直接用的 patch（需重新對 base）。**

---

## 5. B70 狀態與 `/tmp/xuan-xpu-p50*` 清理

- 開始（21:44 UTC）：uptime 2 days 5:04、GPU idle 228 MiB、owner 容器 healthy、zombie 0、dmesg Engine reset 1（baseline）。
- 結束（見 log 時間 23:4x UTC）：uptime 連續（2 days 7:xx，無 reboot）、GPU idle（run 後回 228 MiB）、owner 容器 healthy（3）、zombie 0、dmesg Engine reset **1**（全部 run 1→1）、Oops **0**。最後一次檢查時的 `sudo -n dmesg` 也確認沒有新 reset；`sudo -n docker ps` healthy=3；`ss -ltn` 無異常。
- B70 `/tmp/xuan-xpu-p50*` **保留供核對**：`/tmp/xuan-xpu-p50`（p50 tree + build_host50/build_real50/build_sycl50）、`/tmp/xuan-xpu-p50_logs`（cfg/build/ctest + gated run pre/run/post）、`/tmp/xuan-xpu-p50_out/{cli_t2va,cli_t2va_p49b}`、`/tmp/xuan-xpu-p50_tmp/{dump_check,dump_full,libp13bdit_rebuild.so,…}`。若要清：`rm -rf /tmp/xuan-xpu-p50 /tmp/xuan-xpu-p50_logs /tmp/xuan-xpu-p50_out /tmp/xuan-xpu-p50_tmp /tmp/p50_*`（**本階段沒有清**）。`/tmp/xuan-xpu-p49*`、`/tmp/xuan-xpu-p48*`、`/tmp/xuan-xpu-p47`、`/tmp/xuan-xpu-p46` 沒動。

---

## 6. 剩餘 / Phase 51

1. **Audio 幾何/velocity（第二個 bug，未解）**：gold guider path 的 `audio_scale=4.0`（`latent_shapes`→`model.audio_scale()`）與 `MiniMaxH3Model.forward` 的 `carry = σ_a/σ_v`、`out[1]=(1−scale)·audio_src·carry + (1+(scale−1)·σ_a)·out[1]`、`process_latent_out` audio÷4 → 我們 pipeline 目前 `-raw` only（circulation：audio latent 0.543 / velocity 0.765 / PCM 0.669）。p49b（NIMNIM）逐字套用會變差（3.55/5.00/0.989），已 revert；下一步要先把 **audio raw velocity 的 sign/row-layout/final-layer audio 頭** 與 gold 的 raw（`(vp_packed+3·ia)/4`）逐項分離（probe `out_a` 與 CLI 的 audio velocity mapping cos 0.74 也不一致，仍需核對 adapter `aov` 佈局/sign 與 sampler 的 `x += dt·v`（dt=−1）），再實作正確 recombination（或許在 `xpu_pipeline.cpp` 的 sampler 內以正確 sign；保留 `lock_audio` 語義）。
2. **Per-layer rounding / chaos**：layer 0 已 ~8.6e-4、L49 0.082（fp path、bf16 gold operator）；若要多步/大 shape parity，可評估外鄉人 `xpu-ref2va-precision` 的 f32/compensated ops（non-default；注意與 bf16 gold operator 的關係；NIMNIM 建議保留為實驗、不併入 parity overlay；需 host tests 後 gated）。
3. **snap_frames_17k5 / temporal_shape**：CLI `frames 8→22`、`latent_t=length/4=5` vs owner `temporal_shape(22)=(22,7,37)`；本階段未改；Phase 50 目標的「可選」項未做（時間用於 root-cause 與 audio 分析）。
4. **DiT plan S 上界**：`prepare()` 仍用 `max_seq_len=length/4` 當 DiT plan 的 S（實際 S=37）→ 列 Phase 51（未改；peak 量測 25.x GiB 之前已 < 28 GiB）。
5. **Stage C/B2（two_pass）、reuse_kv、attention/fusion 接線、audio encode、Ref2VA 真 ref media 路徑**：沿用 Phase 48/49 清單，未做。
6. **`p6/p13b` in-tree SYCL build**：仍用 prebuilt `libp13bdit.so`（Phase 45 起的 gap）；CMake `XPU_P13BDIT_LIB` 需先 build。
7. **`--timeout`（CLI 內部）**：沿用 Phase 48（外部 timeout 用）。
8. **`xpu-missing-modules/python/tokenizer.py`**：仍為舊 byte-level python 版（本階段未動）。

---

## 7. 交付物 / repo 佈局

- `XPU_PORT_PHASE50.md`（本檔）
- `xpu/phase50/patches/`：
  - `p49a_dit_adapter_bf16_abi.patch`、`p49a_test_fake_runtime.patch`（NIMNIM 的 root-cause 修復；**p50 tree 已含**（`dit_adapter.cpp` md5 `0b842a52…`、`test_p43_dit_adapter.cpp` 21:01）；對 p48 base 套 p49a 得 `c6d6743d…`，與 tree 的差異是 F3 註解等語意相同）。
  - `p49b_audio_scale_carry_OPTIONAL.patch`（NIMNIM 原 patch，base=`xpu/phase49/work/xpu_pipeline.cpp` `94367df6…`，對 p50 tree 不 clean）。
  - **`p50_xpu_pipeline_audio_scale.patch`**（本階段 adapt p49b 到 p50 tree `xpu_pipeline.cpp` `582a4dd1…` 的 patch；**trial 後已 revert、未採用**，記錄用）。
  - `P49_PROLOGUE_ROOT_CAUSE.md`（NIMNIM 報告，參考）。
- `samples/p50_dit_prologue/`：
  - `logs/`：`ctest_host50.txt`（23/23）、`ctest_real50.txt`（24/24）、`unit_tests50.txt`（dit 432 / CLI 78 / stages 117 / real 39）、`cli_t2va_s42_p50_{pre,run,post}.txt`、`cli_t2va_s42_p49b_{pre,run,post}.txt`、`p50_cli_cmp.py`、`p50_full_cmp.py`、`p50_full_probe.py`、`p50_goldk.py`、`p49_layer_diag_reference.json`。
  - `results/`：`p50_results_layers_sync.json`（prologue/layer 逐項 relL2/maxabs/cos/rms）、`p50_cli_compare_f1only.json`、`p50_cli_compare_p49b_trial.json`、`p50_results_cli_p49b.json`。
  - `results_gold/`：owner gold guider path 的 `p50_goldk_{packed_h,norm1,attn_in,mod0..5}.npy`（9 files）。
- B70 `/tmp/xuan-xpu-p50*`（snap + builds + logs + out + tmp）保留（見 §5 的 `rm -rf` 清單）。**沒有 commit。**
