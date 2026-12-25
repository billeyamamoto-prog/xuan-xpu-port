# XPU 第四十七階段：Standalone pipeline 整合（TE/VAE adapters、stage transitions、plan 量測、cond rows parity、gated 最小 T2VA/Ref2VA sample）（Phase 47，item 134）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）· B70 `/tmp/xuan-xpu-p47`（保留供核對，本階段結束未清）
前置：`XPU_PORT_PHASE46.md`（RoPE 表 runtime 填充、device PCM host-visible copy、audio tail / cond rows 介面、真 weights 最小 shape gated smoke PASS：`text_len=3,T=1,h=4,w=4,audio_t=2` S=11/M=2，VRAM peak 20,943 MiB，`-fno-strict-aliasing`、`p6_last_error` 修正）。

**本階段一句話**：在 B70 `/tmp/xuan-xpu-p47`（**沒有動 bot-2、沒有 commit**）把 standalone pipeline 的 adapter/stage 接線做完並修正 3 個在真 GPU 路徑上才會踩到的 wiring bug（`PinnedStaging` 對 `sycl::malloc_host` 指標呼叫 `std::free`、TE adapter 的 `max_seq_len` hint 被 probe 重開重設、audio VAE decode 的 latent layout 需要 `decode_comfy`），接上 TE → DiT → Stage D decoders 的**分階段 load/free**（measured plan：TE 24.62 GiB、DiT 19.83 GiB、video decoder 9.05 GiB、audio VAE 0.56 GiB；stage plan max_stage 25,217.9 MiB、required 25,476.6 MiB ≤ 32 GiB fits，TE 與 DiT 從不同時駐留），補上 plan 量測 callback、cond rows 真 weights 對照（vs validated `p6_layout.py`，kf 全等、refs cursor 規則列 Phase 48）、P6 的 additive `p6_release_weights`（讓 DiT stage 可以真的釋放 ~19.5 GiB 權重，`p6_close` 原本只釋放 top-level scratch）、real-module injection（`RealDiTAdapter(&P6DiTBackend)` + `HostVideoVaeDecoderAdapter`）、`--use-real-modules` 注入路徑、output dump/`stage_plan_summary`/`stage_transition_log` 等 additive API。**host：ctest 23/23、real-modules 24/24、TE 5/5、dit adapter 342/342、real adapters 39/39、ASan 342/342、SYCL compile（icpx -fsycl）全部 rc 0。** **gated GPU**：第一次 standalone T2VA run **GATE FAIL**（host segfault rc 139 + engine reset 0→1，靜態分析定位到 `PinnedStaging::~PinnedStaging` 的 `std::free` of USM 指標；修正後不再重現）；修正後 **standalone T2VA pipeline PASS**（VRAM peak 25,706 MiB < 28 GiB、stage_ms A≈40 s / B1≈4.2 s（forward）/ D≈39 s、video [1,3,5,64,64] finite maxabs 0.779 rms 0.312、audio 2ch×1600 finite maxabs 0.656 rms 0.190、mux out.mp4 + dump files、gate resets 1→1）；再跑一次確認 VRAM < 28 GiB（25,707 MiB）；**Ref2VA（cond rows active：CondVideo [24,2,4,4] + RefAudio [32,2,2]，segments `[text|CondVideo|RefAudio|audio|video]` S=31）gated PASS**（VRAM peak 25,838 MiB、outputs 與 T2VA 不同：video maxabs 1.0 rms 0.658、audio maxabs 0.5375 rms 0.1224、gate resets 1→1）。全程單 process/單 in-order queue、timeout、每次 run 前後 dmesg/xpu-smi/zombie/container gate；**沒有** crash 以外的其他事故。**整體狀態：B70 開機、GPU idle 228 MiB、owner 容器 healthy、0 zombie、dmesg Engine reset 1（= 唯一一次來自第一次失敗 run 的 reset，而後 4 次 gated run 全部 1→1）、Oops 0。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **Snapshot / 基準** | B70 `/tmp/xuan-xpu-p47/snap` = `/tmp/xuan-xpu-p46/snap`（Phase 46 最終樹）複製而來（**沒有動 bot-2、沒有 commit**）。所有 Phase 47 edits 在其上做；patch 對 `/tmp/xuan-xpu-p46/snap` 的 `patch -p1 --dry-run`：除 `p6_dit.cpp`（獨立 patch，對 repo `xpu/phase6/p6_dit.cpp` `git apply --check` rc 0）外，`p47_all_clean.patch` 18 檔全部 clean（見 §5）。全程 **沒有 commit**。 |
| **Stage transitions（TE→DiT→VAE）** | `xpu_pipeline.cpp` device path（`q_ != nullptr`）改為 **prepare() 只做 probe + measured stage plan（不開 device、不 stage 任何 module）**；`run()` 內：Stage A `load_stage(StageA)`→ `malloc_device(te plan 24.62 GiB + text_embed workspace)` → `im.te->stage(te_buf, bytes)` → TE encode → `finish_stage(StageA)`（`sycl::free`）→ `im.te->release()`；**TE stage buffer 在 DiT stage 開始前就釋放**。Stage B1 `load_stage_without_buffer(B1)`（log 記錄 load/enter）→ `im.dit->stage(nullptr, 0)`（P6DiTBackend::stage → p6/p13b open）→ forward loop → `finish_stage(B1)` → `im.dit->release()` → runtime `rt_close`：`p13b_close` + **`p6_release_weights`（新 additive）** + `p6_close`（frees ~19.5 GiB DiT 權重）。Stage D `load_stage(StageD)`（9.72 GB 單一 buffer）→ vdec stage+decode → audio VAE stage+decode → `finish_stage(StageD)`。host-stub path（`q_==nullptr`）維持 phase-42 行為（stub stage(nullptr,0)、transition log 經 HostStubStageBufferAllocator）。 |
| **Measured stage plan** | `P6DiTRuntime` vtable 新增 optional `plan_device_bytes(user, ckpt, S, M)`（SYCL runtime TU：safetensors header payload 總和 + p13b fp scratch `wscratch` 28672×5376 bf16 294 MiB + hmat 0.25 MiB + p6 workspace(S,M) 逐項 formula 鏡像 + 8 MiB cond margin；probe 時 host-only header scan）；`P6DiTBackend::plan_device_bytes()` 用它（無 callback fallback 回 phase-45 常數）。`ITextEncoder::plan_seq_len()` additive（TE's `cfg_.max_seq_len`），`prepare()` 用 TE 的 seq cap 而非 latent frames 計 plan（修正 phase-42 的語意不合）。`IVideoVaeDecoder::plan_device_bytes`（real adapter 回 `VideoVaeDecoderXpu::plan_device_bytes(1, clip_latent_t, h, w)`）納入 stage plan `video_vae` = max(encoder, decoder)。**實測（host probe→真 weights→smoke）**：TE 24.62 GiB（S=256；S=6144 27.70 GiB）、DiT 19.83 GiB、video decoder 9.05 GiB（weights 9.03 GiB；plan_t7_h4w4 = 9,719,772,672 B）、video encoder 0.72 GiB（plan(2,4,4) 754,922,944 B）、audio VAE 0.56 GiB（plan(1,2,2) 606,040,576 B；workspace 819,200 B）。stage plan：`max_stage 25,217.9 MiB`、`required (+256 MiB headroom) 25,476.6 MiB`、fits（budget 32,768 MiB）。**真 run VRAM peak 25,706–25,707 MiB（T2VA）、25,838 MiB（Ref2VA）< 28 GiB**；波形：293 → TE stage 25,520…25,707 → 1,189 → DiT open 至 20,966 → 20,787 → 12,248/9,767（Stage D stage buffer）→ 9,805 → 537 → 228 idle。 |
| **Wiring gaps 修正（真 GPU 才踩到）** | (1) **`PinnedStaging::~PinnedStaging` `std::free(sycl::malloc_host 指標)`**：`HostAudioVaeAdapter::alloc_workspace` 的 transient `VmmStagingAllocator`（`staging_.init` = `sycl::malloc_host(4 MiB)`）死亡時 std::free → glibc heap corruption → **第一次 gated T2VA run host segfault（rc 139, libc free）+ dmesg bcs engine reset 0→1**。修：destructor 在 `q_` 已知時用 `sycl::free(ptr,*q_)`（host stub fallback 保留 std::free）；adapter 再顯式 `alloc.release(*q_)`。修正後所有 run 乾淨（reset 1→1）。(2) **TE `max_seq_len` hint 被 probe 重設**：`HostTextEncoderAdapter::probe` 每次 `open_and_probe` 都 reset `cfg_`，prepare() 的再 probe 讓 plan 變 plan(6144)=27.70 GiB（VRAM 28,986 MiB，略超 28 GiB）→ 修：adapter 記住 hint 並在每次 probe 成功後重套（`set_max_seq_len`）。之後 TE plan 24.62 GiB、peak 25.7 GiB。(3) **Audio VAE decode layout**：pipeline audio latent 是 `[C32, stereo2, T]`（ComfyUI layout）；`AudioVaeXpu::decode` 要 xuan layout `[B,S,C,T]` → adapter 改用 `decode_comfy`；workspace 用 `real_.plan_workspace_bytes()`（phase-45 的 heuristic 可能小於需求）。(4) **DiT audio tail**：pipeline 的 latent/velocity buffer 改成單一 combined `[video | audio]` 配置（`video_x = base, audio_x = base + video_numel`、`v_pred` 同），`configure_latent_geometry(..., video_numel + audio_numel)` → RealDiTAdapter pass `hidden_numel` = video+audio → P6DiTBackend 的 audio tail rows 被 embed、audio velocity out 被寫；sampler 仍各自 step video/audio numels。(5) **TE hidden (5120) vs DiT seam hidden (5376)**：pipeline Stage A 在 TE encode 後把 `text_embed`（及 neg）從 te_hidden(5120) 重新 layout 為 DiT hidden(5376, zero-pad)：seam stride 一致（P6 讀前 kTextDim=5120 欄）。(6) **`sycl::queue` forward declaration**：`xpu_pipeline.hpp` / `module_interfaces.hpp` 的 `namespace sycl { class queue; }` 在 icpx -fsycl 下與 oneAPI 的 `sycl::_V1::queue` + using 衝突 → `#if defined(SYCL_LANGUAGE_VERSION) #include <sycl/sycl.hpp> #else forward...`；`xpu-pipeline-integration/include/sycl/sycl.hpp` 的 stub 也在 DPC++ 下 `#include_next <sycl/sycl.hpp>`（否則 include 自己造成 `namespace sycl` 未定義）。**另：pipeline_integration 的 host libs 在 CMake SYCL build（`CXX=icpx`）下其實沒有加 `-fsycl`（用 stub queue）→ 本次 smoke 改為全部 host TU 用 `icpx -fsycl` 逐一編譯（`obj47/*_real.o`）**，見 §4/§6 注意。 |
| **Real-module injection / `--use-real-modules`** | `build_and_inject_real_modules`（`XPU_PIPELINE_USE_REAL_MODULES`）現在真的注入 `RealDiTAdapter(&P6DiTBackend)`（`spec.use_real_dit` 預設 true；host build `p6dit_runtime()` weak nullptr → fail-closed 明示）與 `HostVideoVaeDecoderAdapter`（xpu-av-vd `VideoVaeDecoderXpu`，`IVideoVaeDecoder` seam，`spec.use_real_video_decoder` 預設 true）；`build_and_inject_real_modules_ex` 回 `RealModulesHandles`。`SyntheticModelSpec` 加 `te_max_seq_len`、`video_vae_decoder_path`、`use_real_dit`、`use_real_video_decoder`、`dump_*_path`、`cond_*`（Ref2VA cond latents）、`seed_initial_latent`；`--use-real-modules` CLI 路徑（`xpu-cli-runner/src/cli_runner.cpp`）沿 `build_and_inject_real_modules(*pipeline_, q, real_spec, err)` → 現在會帶真 DiT（`make_pipeline_config` 源自 Phase 42 的 filled spec；本次未改 CLI runner，只是注入函式本身變真）。 |
| **Cond rows / Ref2VA** | `PipelineConfig` additive：`cond_video_latent/numel/t/h/w/sub_index`、`cond_audio_latent/numel/t`；`Pipeline::run` 在 caller 給 cond latents 時建 `[text | CondVideo | RefAudio | audio | video]` 的 `H3SegmentDesc` 表與 cond pointers 傳給 `IDiT::forward_step_cfg_audio/cfg/forward_step`。`P6DiTBackend` 的 mod table 修成 validated `p6_layout.build_t_rows` 的 round-6 正規化（always 4-label set `{t_v, t_a, max(t_v,0.999), max(t_a,1.0)}` → unique sorted；phase-46 條件式 M 表改正）。**cond rows parity（host，CPU，vs `p6_layout.py` + owner torch CPU，唯讀）**：kf0/kf2（CondVideo keyframe `sub_index`=0/2）**positions maxabs 0（kf0）/3.33e-9（kf2）、cos/sin ≤ 1.8e-7、text cos ≤ 6e-8、S=15、M=4、tvals ≤ 1.3e-8、mod segments 全等**（PASS）；**refs 幾何**：rows/S=25、M=4、tvals、mod segments 全等，**但 positions 與 validated ref2va cursor 規則不同（maxabs 4.667）→ 列 Phase 48 缺口**（phase-46 的 `p6_rope_positions_segments` 只實作 keyframe-style `cond_t = text_len + FRAME_RESCALE*sub_index` 與 RefAudio `cursor=text_len`；validated refs 的 cursor 依 ref block 前進：image +1、audio +rt、video +max(rt, t_spans)）。3 組 case 的 reference 資料是 `gen_cond_ref.py`（owner venv torch CPU 唯讀）產生的 `p47_cond_ref_data.hpp`。 |
| **Host 驗證（CPU-only）** | host build（`XPU_BUILD_SYCL=OFF`、`XPU_PIPELINE_USE_REAL_MODULES=OFF`）：configure rc 0、build rc 0、**ctest 23/23 passed**；real-modules build：build rc 0、**ctest 24/24 passed**；TE `tests/run_tests.sh` **ALL HOST TESTS PASS（5/5）**；`xpu_p43_dit_adapter_test` **342 assertions（0 failed）**（phase-46 266 + phase-47 76：cond parity、stage transitions/plan、pipeline cond wiring/outputs、fake plan callback、M 表更新）；`xpu_p43_real_adapters_test` **39 assertions（0 failed）**（原 25 + phase-47 14：video decoder adapter、real-DiT switch fail-closed）；**ASan build（-fsanitize=address）adapter test 342/342、0 ASan errors**；SYCL compile（icpx -fsycl，只編譯）：`xpu_pipeline.cpp`、`dit_adapter.cpp`、`pipeline_stages.cpp`、`stage_plan_manager.cpp`、`host_modules.cpp`、`dit_p6_sycl_runtime.cpp`（p6 / `-DP6DIT_USE_P13B_FP=1`）全部 rc 0（`-fno-strict-aliasing` 保持）。 |
| **gated GPU sample** | 見 §4：失敗 run（rc 139、reset 0→1）→ 靜態分析修 `PinnedStaging` → 修正後 **T2VA PASS**（VRAM 25,706 MiB；stage_ms A=40,139、B1=4,152（forward loop；DiT open 14.3 s 不在 B1 timer 內，見 §4.3）、D=38,975；video [1,3,5,64,64] finite maxabs 0.77897 rms 0.31191；audio 2×1600 finite maxabs 0.656 rms 0.19012；mux out.mp4 5,842 B；dump video 245,760 B / audio 12,800 B / summary.json）→ 再跑兩次確認（VRAM 25,707 MiB、dump 檔齊）→ **Ref2VA PASS**（S=31 cond rows；VRAM 25,838 MiB；video maxabs 1.0 rms 0.65831；audio maxabs 0.5375 rms 0.12241；out.mp4 5,509 B；dump 同尺寸）。全部 gate：**resets 1→1、Oops 0→0、zombies 0→0、owner 容器 healthy、GPU idle 228 MiB**。 |
| **B70 狀態** | 開始：uptime 1 day 22:04、GPU idle 228 MiB、owner 容器 healthy、zombie 0、dmesg reset 0、Oops 0。結束（08:52:44Z / 16:52 CST）：uptime **2 days 12 min（連續、無 reboot）**、GPU idle 228 MiB、owner 容器 healthy、zombie 0、dmesg Engine reset **1**（= 第一次失敗 run 的 bcs engine reset，其後 4 次 gated run 全部 1→1）、Oops **0**。**沒有停/重啟 owner 容器；沒有改 owner venv / `~/h3-intel` / 系統套件。** |
| **B70 `/tmp/xuan-xpu-p47`** | **保留供核對**：`snap/`（最終樹 + `build_{host47,real47,sycl47,asan47}`）、`patches47/`、`logs/`、`bins/`、`obj47/`、`p6build/`（含重建的 `libp13bdit.so` = p6+p13b+`p6_release_weights`）、`out_t2va/`、`out_ref2va/`、`tools/`。若要清：`rm -rf /tmp/xuan-xpu-p47`（**本階段沒有清**）。`/tmp/xuan-xpu-p46` 沒動（p46 smoke 用；本階段 `p6build` 是從它複製後改+重建）。 |
| **交付物** | `XPU_PORT_PHASE47.md`（本檔）、`xpu/phase47/patches/`（每檔 patch + `p47_all_clean.patch` + `p6_dit.cpp.patch` + `p47_cond_ref_data.hpp` + `dry_run.log`）、`xpu/phase47/work/`（最終檔 19 檔 + `p6_dit.cpp`）、`samples/p47_standalone_sample/`（`p47_standalone_smoke.cpp`、`p47_run_smoke.sh`、`gen_cond_ref.py`、`tools/plan_probe.cpp`、`logs/`（48 檔，含 6 次 gated run 的 runner/pre/post/vram、ctest、asan、te、sycl compile、plan_probe、md5、results47.json）、`results_t2va/`、`results_ref2va/`）。**沒有 commit。** |

---

## 1. Snapshot 與基準

- B70：`cp -a /tmp/xuan-xpu-p46/snap /tmp/xuan-xpu-p47/snap`（Phase 46 最終樹；md5 與 repo `xpu/phase46/work/*` 一致）。所有 Phase 47 修改在其上做。
- `patch -p1 --dry-run` 驗證：`p47_all_clean.patch`（18 檔，xpu-pipeline / xpu-pipeline-integration / xpu-vmm-staging-allocator）對 `/tmp/xuan-xpu-p46/snap` **全部 clean**（`patches/dry_run.log`：18 個 checking file；唯一 skip 是 `p6_dit.cpp`——snapshot 沒有 `xpu/phase6/` 目錄，故 `p6_dit.cpp.patch` 獨立（對 repo `xpu/phase6/p6_dit.cpp` `git apply --check -p1` rc 0；repo 檔 md5 `142ddee6…` = p46build src）。
- 最終檔 md5：`samples/p47_standalone_sample/logs/md5_p47_files.txt`（dit_adapter.hpp `6818cf3b…`、xpu_pipeline.cpp `45266883…`、dit_adapter.cpp `c8830b23…`、host_modules.hpp `9f5eac35…`、host_modules.cpp `5b3fbcc7…`、test_p43_dit_adapter.cpp `7c614264…`、dit_p6_sycl_runtime.cpp `953331b0…`、vmm_staging_allocator.cpp `c37b47ab…`、p6_dit.cpp `58ca68cb…`、libp13bdit.so `67fefaa9…` 等）。

---

## 2. Adapter / stage wiring 清單（phase 47 做完的）

### 2.1 Stage 分階段 load/free（`xpu_pipeline.cpp`、`stage_plan_manager.*`、`stage_plan_manager.hpp`）

- **prepare()（device path）**：`probe` 各 module（host-only：TE open_and_probe、video VAE encoder load、audio VAE probe、video decoder probe、P6DiTBackend probe）→ **measured** `compute_stage_plan`（TE plan(te->plan_seq_len())、DiT `P6DiTBackend::plan_device_bytes()`（runtime plan callback）、video_vae = max(encoder plan, decoder plan)、audio VAE plan）→ 檢查 budget（fail-closed）→ `stage_mgr.install`（allocator = `SyclStageBufferAllocator(q_)`；host-stub path = `HostStubStageBufferAllocator`）。**device path 不 stage 任何 module**（phase-42 會在 prepare 就 stage TE）。
- **run() Stage A**：`load_stage(StageA)`（`sycl::malloc_device(resident_bytes)`，resident = TE plan + text_embed workspace）→ `im.te->stage(te_buf, te_buf_bytes)`（TE plan 檢查）→ TE encode → relayout text_embed 5120→5376（DiT hidden）→ `finish_stage(StageA)`（free 24.62 GiB）→ `im.te->release()`。**TE 與 DiT 永不同時駐留**（VRAM 波峰：25.7 GiB → 1.2 GiB → 20.9 GiB）。
- **run() Stage B1**：`load_stage_without_buffer(B1)`（新 API：只記 load/enter transition，不 alloc；P6 runtime 自己配置 ~19.5 GiB 權重，若再 alloc plan buffer 會 double-count 32 GiB）→ `im.dit->stage(nullptr, 0)`（→ `P6DiTBackend::stage` → `rt->open` = p6_open/p13b_open：weights upload；`rope_inv_freq` 從 safetensors header 讀）→ forward loop（`forward_step_cfg_audio`：cfg=1 → 單 pos branch；`v_pred` combined [video|audio]）→ `finish_stage(B1)` → `im.dit->release()` → runtime `rt_close`：**`p13b_close` + `p6_release_weights`（additive，新）+ `p6_close`**：釋放 ~19.5 GiB 權重（p13b scratch → p6 weights → top-level scratch）。
- **run() Stage D**：`load_stage(StageD)`（單一 9.72 GB buffer，resident = max(video encoder 0.72 GiB, video decoder 9.05 GiB, audio VAE 0.56 GiB) + text_embed workspace = 9.72 GB + 2.75 MB）→ `im.vdec->stage(vdbuf, vdbytes)`（VideoVaeDecoderXpu weights H2D）→ `im.vdec->decode(video_x, t,h,w, ws, ws_bytes, rgb_dev)`（ws = `plan_workspace_bytes(2,4,4)` 30.78 MB；rgb 245,760 B，device → host copy `q->memcpy` + wait）→ audio VAE `im.avae->stage(adbuf, adbytes)`（同 buffer 重疊使用，video decoder 已不再用）→ `im.avae->decode(...)`（HostAudioVaeAdapter 改 `decode_comfy`；`plan_workspace_bytes` 4 MiB arena）→ `finish_stage(StageD)`（free）。**Stage D 的 decoders 是 sequentially loaded（video decoder → audio VAE）在同一個 stage buffer 內**。
- **host-stub path（`q_==nullptr`）**：prepare 仍做 `te->stage(nullptr,0)` + `load/enter/finish(StageA)` 的 transition log（測試看得到），其餘 stub modules `stage(nullptr,0)`；run() 走 host vectors/回傳值（phase-42/45 行為）。`stage_transition_log()`/`te_stage_resident()`/`dit_stage_resident()` additive API。
- **release()**：清 `stage_mgr.free_all_buffers()`、residency flags、`prepared=false`；早退路徑都 `free_owned_latents()`。
- 註：每階段 `finish_stage` 於成功路徑呼叫；若 run() 中途 fail-return，殘留的 stage buffer 由 `Pipeline::release()` → `free_all_buffers()` 釋放（測試/呼叫端應在 error 後呼叫 release，`Pipeline::~Pipeline` 也會）。

### 2.2 Plan 量測（`dit_adapter.*`、`dit_p6_sycl_runtime.cpp`、pipeline/docs）

- `P6DiTRuntime` 新 field：`size_t (*plan_device_bytes)(void* user, const char* ckpt, int32_t S, int32_t M)`；`P6DiTBackend::plan_device_bytes()` 有 callback 就用 measured（`rt->plan_device_bytes(user, impl_->ckpt.c_str(), S, 2)`），否則回 phase-45 常數 20 GiB+64 MiB。
- 真 runtime `rt_plan_device_bytes`：`read_weights_bytes(ckpt)`（safetensors header `data_offsets` payload 總和，**不 mmap 21 GB 檔**、`pread`-like fread header）＋`kP13bWscratchBytes`（28672×5376 bf16=294 MiB）＋`kP13bHmatBytes`（256×256×4=0.25 MiB）＋`p6_workspace_bytes(S,M)`（鏡像 `p5_dit_run.cpp::alloc_ws()`：x, qkv, attn, fc1, delta, qi8, qscale, mod_row, final_mod_row, mod6×6, raw_adaln, te, cosf, sinf, tvals；用 HIDDEN=5376, INNER=7168, FFN=14336, ADALN_N=96768, M×3 係數）＋8 MiB cond margin。`rt_open` 之後 `weights_bytes` cached；probe-time 首次呼叫時 fresh scan。
- 量測結果（`logs/plan_probe47.txt` + smoke log）：
  - TE：S=8 24.499 GiB / S=16 24.502 / S=32 24.510 / S=64 24.526 / S=128 24.557 / **S=256 24.624 GiB** / S=6144 27.699 GiB（hidden 5120、50 layers）。
  - DiT（ref2va int8 convrot）：**19.83 GiB**（smoke 報）。
  - Video decoder（minimax_h3_video_vae_fp16.safetensors）：weights 9,694,125,312 B；plan(1, ct=7, 4, 4) 9,719,772,672 B（9.05 GiB）；ws(2,4,4) 30.78 MB；decode_output_frames(2)=5、frames(1)=1。
  - Video encoder：plan(2,4,4) 754,922,944 B（0.72 GiB）；int8_convrot 檔 probe 失敗（safetensors header JSON parse）→ 用 fp16 檔（encoder/decoder 都 probe 成功）。
  - Audio VAE：weights 605,221,376 B；plan(1,2,2) 606,040,576 B（0.56 GiB）；ws(1,2,2) 819,200 B。
  - Stage plan（smoke 實測）：`max_stage 25,217.9 MiB, required(+256 MiB headroom) 25,476.6 MiB, fits=1, stages=3`（A/B1/D）。
  - 真 run VRAM peak：**25,706 / 25,707 MiB**（T2VA，3 次；< 28 GiB）與 **25,838 MiB**（Ref2VA）。
  - phase-46 的保守常數 20.06 GiB（21,541,945,344 B）已由 measured plan 取代（test 用 fake runtime 的 fake plan callback 驗證 measured 值被採用；無 callback 才 fallback 常數）。

### 2.3 Adapter 修正（phase-47）

- **HostAudioVaeAdapter::decode** → `real_.decode_comfy`（ComfyUI `[C,S,T]` layout），並用 `real_.plan_workspace_bytes()` 取代 heuristic。
- **HostAudioVaeAdapter::alloc_workspace**：`alloc.release(*q_)`（free pinned staging via queue）前的 `VmmStagingAllocator` 生命週期問題；`PinnedStaging::~PinnedStaging` 改用 `sycl::free(ptr, *q_)` when q_（host stub fallback std::free）。
- **HostTextEncoderAdapter**：`set_max_seq_len(n)` 記 hint（`max_seq_len_hint_`），`probe()` 成功後 re-apply（`open_and_probe` 重設 cfg_）；`plan_seq_len()` 回 `real_.config().max_seq_len`。
- **HostVideoVaeDecoderAdapter（新）**：wraps `xpu_av_vd::VideoVaeDecoderXpu`（`IVideoVaeDecoder` seam；`stage(q, buffer, bytes)`、`decode(latent, t, h, w, ws, ws_bytes, rgb, err)`、`plan_workspace_bytes`、`plan_device_bytes(1, clip_latent_t, h, w)`、`output_frames(t)`）。
- **RealDiTAdapter / P6DiTBackend**：`hidden_numel` = combined [video|audio]（pipeline 端）；adapter 的 out_velocity/audio_out 對應 combined buffer 的 views。
- **Pipeline Stage A**：TE hidden → DiT hidden relayout（5120→5376 zero-pad）與 CFG neg embed 同步處理。
- **Pipeline Stage D**：`set_video_vae_decoder(IVideoVaeDecoder*)`（additive；owner 不負責，caller 持有）；`last_outputs()`（video_pixels / video_shape / audio_pcm / audio_channels / audio_samples / latent_t/h/w / has_video/has_audio / mux_path）；`set_output_dump_paths(video, audio, summary)`（raw f32 + JSON summary，host-visible copies，fail-closed）。
- **cond rows**：`PipelineConfig` cond fields；run() 建 segments；`p6_make_mod_table` round-6 validated 表（always {t_v, t_a, 0.999, 1.0} unique sorted；M=4 for T2VA 0.2/0.4 → phase-46 tests 的 M==2 改成 M==4 並加 tvals 值檢查）；cond latent numel 驗證沿用 phase-46 `P6DiTBackend` fail-closed。
- **real-module injection**：`build_and_inject_real_modules` → real DiT + real video decoder adapter；`build_and_inject_real_modules_ex` + `RealModulesHandles`；`spec.use_real_dit = false` 可退回 HostDiT stub（host-only tests）。
- **SYCL 編譯性**：`#if defined(SYCL_LANGUAGE_VERSION) #include <sycl/sycl.hpp>` 於 `module_interfaces.hpp`/`xpu_pipeline.hpp`（移除與 oneAPI 衝突的 forward decl）；`xpu-pipeline-integration/include/sycl/sycl.hpp` stub 在 DPC++ 下 `#include_next`；`-fno-strict-aliasing` 保持。
- **additive API 清單**（全在既有 header，default no-op/0 不破壞舊實作）：`ITextEncoder::plan_seq_len()`、`IVideoVaeDecoder::{output_frames, stage, plan_device_bytes}`、`Pipeline::{set_video_vae_decoder, stage_plan_summary, stage_transition_log, te_stage_resident, dit_stage_resident, last_outputs, set_output_dump_paths}`、`StagePlanManager::load_stage_without_buffer`、`StagePlanSummary`/`StageDOutputs` structs、`P6DiTRuntime::plan_device_bytes`、`p6_release_weights`（p6_dit.cpp）、`p6_last_error` 沿用。

### 2.4 沒改的東西

- DiT 數學/參數：`p5_dit_run.cpp`、`p13b_dit.cpp`、p6 的 load/forward 程式碼 **未改**；`p6_dit.cpp` 只新增 additive `p6_release_weights()`（frees device weight pointers；不動 math/load）——列為 phase-47 additive patch（`p6_dit.cpp.patch`）。
- TE/VAE/av-vd/video-vae-encode 模組內部（除 `vmm_staging_allocator.cpp` 的 `PinnedStaging` destructor fix）；TE3/p41fix、`-fno-strict-aliasing`、`p6_last_error` 沿用。
- `p6_close` 行為不變（仍只 free top-level）；新 `p6_release_weights` 在 rt_close 呼叫。
- host-stub path 的 phase-42 behaviour 與 host-stub tests 的行為不變（stub modules 仍 `stage(nullptr,0)` 於 prepare）。

---

## 3. Host 驗證（CPU-only）

| 檢查 | 指令 | 結果 |
|---|---|---|
| host configure | `cmake -S . -B build_host47 -DXPU_BUILD_SYCL=OFF -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON -DXPU_VAE_USE_ONEDNN=OFF` | **rc 0** |
| host build | `make -C build_host47 -k -j16` | **rc 0**（0 errors） |
| host ctest | `ctest --test-dir build_host47 --output-on-failure` | **23/23 passed** |
| real-modules configure/build/ctest | `-DXPU_PIPELINE_USE_REAL_MODULES=ON` → make → ctest | rc 0 / rc 0 / **24/24 passed** |
| TE host tests | `cd xpu-qwen3vl-encoder && OUT=… bash tests/run_tests.sh` | **ALL HOST TESTS PASS（5/5）** |
| dit adapter test | `./build_host47/xpu_pipeline_integration/xpu_p43_dit_adapter_test` | **342 assertions, 0 failed**（phase-46 266 + 76） |
| real adapters test | `./build_real47/xpu_pipeline_integration/xpu_p43_real_adapters_test` | **39 assertions, 0 failed**（原 25 + 14） |
| ASan | `-fsanitize=address` build → adapter test | **342/342, 0 ASan errors** |
| SYCL compile（只編譯） | `icpx -fsycl -O2 -std=c++20 -fno-strict-aliasing -c`：`xpu_pipeline.cpp`、`dit_adapter.cpp`、`pipeline_stages.cpp`、`stage_plan_manager.cpp`、`host_modules.cpp`（`-DXPU_PIPELINE_USE_REAL_MODULES`）、`dit_p6_sycl_runtime.cpp`（`-DP6DIT_USE_P13B_FP=1` 與 p6 模式） | **全部 rc 0** |
| SYCL superbuild targets | `CXX=icpx cmake -DXPU_BUILD_SYCL=ON -DXPU_PIPELINE_USE_REAL_MODULES=ON -DCMAKE_CXX_FLAGS=-fno-strict-aliasing …` → `make xpu_av_vd xpu_qwen3vl_encoder_sycl xpu_pipeline xpu_pipeline_integration_host xpu_missing_modules_host xpu_conditioning_host xpu_preprocess_host xpu_elementwise_host xpu_vmm_staging_allocator_host xpu_video_vae_encode` | **rc 0**（注意：pipeline/integration 的 CMake host lib 在 icpx build 下沒加 `-fsycl` → 用 stub queue；smoke 用自行以 icpx -fsycl 編的 `*_real.o`） |
| link smoke | `icpx -fsycl … p47_smoke.o dit_p6_sycl_runtime_fp.o *_real.o … libp13bdit.so -ldnnl -ldl` | **rc 0** |
| plan probe（CPU） | `plan_probe`（host mmap probe，0 GPU） | TE/Audio/VideoDecoder/VideoEncoder 的 plan 數字（§2.2） |
| patch dry-run | `patch -p1 --dry-run < p47_all_clean.patch`（18 檔）＋ `git apply --check p6_dit.cpp.patch` | **clean**（18 檔；p6_dit 對 repo 檔 clean） |

**沒有執行**：owner venv 寫入、容器重啟、`~/h3-intel` 修改。

---

## 4. Gated GPU sample（真 weights）

### 4.1 前置（preflight，全部齊備才跑）

- 必要 adapter/權重/介面：TE `Qwen3VLEncoderXpu`（`qwen3vl_32b_minimax_h3_int8_convrot.safetensors`，hidden 5120、50 layers，probe host mmap OK）；DiT `P6DiTBackend`→`libp13bdit.so`（`p13b_forward_fp` fp path）+ runtime TU（`rope.inv_freq` read OK）；video VAE decoder `VideoVaeDecoderXpu`（`minimax_h3_video_vae_fp16.safetensors`，probe OK、weights 9.03 GiB）；video VAE encoder（同檔，probe OK；Stage D 用 decoder adapter）；audio VAE `AudioVaeXpu`（`minimax_h3_audio_vae_fp32.safetensors`，probe OK）；tokenizer `qwen35_tokenizer/{vocab.json,merges.txt}`（owner vendor read-only；QwenTokenizer encode OK）。
- **plan/VRAM per stage**：TE 24.62 GiB、DiT 19.83 GiB、video decoder 9.05 GiB、audio VAE 0.56 GiB、encoder 0.72 GiB — 都 < 28 GiB；stage plan `max_stage 25,217.9 MiB`、`required 25,476.6 MiB` ≤ 32 GiB（fits）；host RAM 31,852 MB total / ~29.8 GB available（< 31 GB 使用）。
- 最小 shape：width=64,height=64,length=8（latent_t=2, latent_h=4, latent_w=4；audio latent_t=2），steps=1，cfg=1.0，shift_v=12/shift_a=3，prompt `"hello world"`（tokenizer → 11 tokens；S = text 11 + audio 4 + video 8 = 23 for T2VA；Ref2VA + CondVideo 8 + RefAudio 4 → 31）；TE workspace seq cap 256（`te_max_seq_len=256` ↑ phase-44 validated band；plan 24.62 GiB）。
- **driver**：`samples/p47_standalone_sample/p47_standalone_smoke.cpp`（1 process、1 in-order `sycl::queue`、1 Pipeline）；**runner**：`p47_run_smoke.sh`（pre snapshot → VRAM poll（0.3 s×1200）→ `XPU_P47_TRACE=1 timeout --signal=KILL 300` → post snapshot → gate：rc==0 且 resets/Oops/zombies 不變 → 否則 rc 99）。

### 4.2 結果（6 次 gated run：1 次 FAIL、5 次 PASS；`logs/smoke_*_runner*.txt`）

| run | 模式 | gate | VRAM peak | 結果 |
|---|---|---|---|---|
| `smoke_t2va_runner.txt`（首次，attempt 1） | t2va | **FAIL**：`resets 0 -> 1, Oops 0 -> 0, zombies 0 -> 0, rc=139` | 28,986 MiB | **host segfault**（dmesg：`p47_standalone_[3269590]: segfault at 7151291ffff8 … in libc.so.6`，08:18:55Z，跑 ~111 s）+ **dmesg `xe … Engine reset: engine_class=bcs`（0→1）**（1.5 s 後，次生於 host crash 的 in-flight GPU work）。stdout buffered → log 只有 core-dump 行。VRAM 波形：TE stage 28,853–28,986（= plan(6144) 27.70 GiB，因 probe 重設 max_seq_len）→ DiT 20,789 → 12,434 → 9,767 plateau → crash。 |
| `smoke_t2va_runner_2.txt`（修 PinnedStaging 後） | t2va | **PASS**：`resets 1 -> 1, Oops 0 -> 0, zombies 0 -> 0, rc=0` | 28,986 MiB（TE plan 27.70 GiB — probe 重設 max_seq_len 未修） | 全 pipeline 跑通（mux 產 mp4）但 VRAM 28.3 GiB > 28 GiB target；outputs 如後。 |
| `smoke_t2va_runner_3.txt`（再修 TE hint re-apply） | t2va | **PASS** `resets 1 -> 1 … rc=0` | **25,706 MiB** | **T2VA PASS**：TE plan 24.62 GiB；stage plan fits；video/audio finite；stage_ms A=40,139 B1=4,152 C=0 B2=0 D=38,975。 |
| `smoke_t2va_runner_4.txt`（dump paths 啟用） | t2va | **PASS** `resets 1 -> 1 … rc=0` | **25,707 MiB** | 同上 outputs；**dump files 寫出**：`video_pixels.f32` 245,760 B、`audio_pcm.f32` 12,800 B、`summary.json`、`out.mp4` 5,842 B。 |
| `smoke_ref2va_runner.txt`（Ref2VA 第一次，cond 未生效——`make_pipeline_config` 未 copy cond 欄位） | ref2va | PASS | 25,707 MiB | 實際上是 T2VA 的輸出（與 T2VA 相同）；發現 `make_pipeline_config` 沒 copy cond 欄位 → 修。 |
| `smoke_ref2va_runner_2.txt`（cond rows active） | ref2va | **PASS** `resets 1 -> 1, Oops 0 -> 0, zombies 0 -> 0, rc=0` | **25,838 MiB** | **Ref2VA PASS**：CondVideo [24,2,4,4] + RefAudio [32,2,2]、segments `[text|CondVideo|RefAudio|audio|video]`（S=31）；outputs 與 T2VA 不同：video maxabs 1.0 rms 0.65831、audio maxabs 0.5375 rms 0.12241；out.mp4 5,509 B；dump 同尺寸；stage_ms A=38,991 B1=4,227 D=39,583。 |

**T2VA 通過 run 的細節（runner_4，`logs/smoke_t2va_run.txt`）**：
```
[smoke47] queue in_order=1
[smoke47] prepare ok in 877.1 ms
[smoke47] measured plan: TE 24.62 GiB, DiT 19.83 GiB, video VAE (max enc/dec) 9.05 GiB, audio VAE 0.56 GiB
[smoke47] stage plan: max_stage 25217.9 MiB, required(+headroom) 25476.6 MiB, fits=1, stages=3
[p47 trace] stage A: TE stage loaded/staged; encoding
[p47 trace] stage A: TE stage finished (buffer freed)
[p47 trace] stage B1: DiT staged (weights open)
[p47 trace] stage B1: DiT forward step done
[p47 trace] stage B1: DiT stage finished (weights freed)
[p47 trace] stage D: entered
[p47 trace] stage D: video decoder staged
[p47 trace] stage D: video decoder decode returned / video rgb copied to host
[p47 trace] stage D: audio VAE staged / audio decode returned / mux starting / mux returned / dump done
[smoke47] run ok in 96567.3 ms: stage_ms A=39262 B1=4168 C=0 B2=0 D=38815
[smoke47] outputs: video=1 numel=61440 shape=[1,3,5,64,64] finite=1 maxabs=7.7897e-01 rms=3.1191e-01
[smoke47] outputs: audio=1 channels=2 samples=1600 numel=3200 finite=1 maxabs=6.5600e-01 rms=1.9012e-01
[smoke47] outputs nonzero: video=1 audio=1
[smoke47] transitions:
stage_a_encode 0->1 ok=1 loaded / 1->2 ok=1 entered / 2->3 ok=1 finished
stage_b1_sample 0->1 ok=1 loaded / 1->2 ok=1 entered / 2->3 ok=1 finished
stage_d_decode 0->1 ok=1 loaded / 1->2 ok=1 entered / 2->3 ok=1 finished
[smoke47] PASS (rc 0)
--- vram peak: 25707 MiB ---
== gate: resets 1 -> 1, Oops 0 -> 0, zombies 0 -> 0, rc=0 ==   GATE: PASS
```

### 4.3 時間（trace，run 4；wall 96.6 s + 啟動/預備 ≈ 108–115 s）

| 區間 | 時間（ms，trace 差值） | 說明 |
|---|---|---|
| prepare（host probe + plan） | 877–950 ms | 不開 device |
| prepare→TE staged（Stage A load+stage） | ~35.6 s | `sycl::malloc_device` 24.62 GiB + TE `stage()` H2D（~64 MiB pinned staging chunk） |
| TE encode（11 tokens，S=11）+ finish | 4.5 s（stageA 開頭→TE stage finished） | 含 relayout / release；TE encode ~1–4 s |
| DiT staged（open） | 14.3 s | p6/p13b open：weights H2D（19.5 GiB） |
| DiT forward step（S=23, M=3, 50 blocks + final） | 4.15 s | p13b fp path（`rt->forward` → `p13b_forward_fp`） |
| DiT stage finished（release/free） | 14 ms | `p13b_close` + `p6_release_weights` + `p6_close` |
| Stage D：video decoder staged | ~18 s | weights 9.69 GB H2D |
| Stage D：video decode（t=2,h=4,w=4 → 5 frames） | ~19.8 s | `VideoVaeDecoderXpu::decode`（vendor temporal chunk plan：1 chunk、1 tile） |
| Stage D：audio VAE staged | 0.56 s | weights 605 MB H2D |
| Stage D：audio decode（T=2） | 22 ms | `decode_comfy` |
| mux（ffmpeg） | 0.6 s | H.264 + AAC mp4 |
| dump | ~1 ms | f32 files + json |
| **wall** | **96.6 s run / ~108–115 s 含啟動** | stage_ms：A≈39–40 s、B1≈4.15 s（**注意 B1 timer 只含 forward loop；DiT open 14.3 s 在 B1 stage load 內、不計入**）、D≈38.8–39.6 s |

### 4.4 VRAM 波形（run 4 poll，0.3 s×1200；`smoke_t2va_vram_poll.txt`）

```
293 (baseline) → 25,520–25,707（TE stage：oscillating，約 35–40 s）→ 1,189 → 25→20,966（DiT open，上升曲線）
→ 20,787 → 12,248 → 9,767（Stage D stage buffer 9.72 GB + decoder 權重）→ 9,805 plateau（~27 s）
→ 537 → 514 → 228（release/exit, idle）
```
**peak = 25,707 MiB（25.1 GiB）< 28 GiB**；DiT peak ~20,966 MiB（≈ phase-46 的 20,943）。Ref2VA run peak 25,838 MiB。

### 4.5 輸出（真 weights、minimal shape）

- **T2VA**（`results_t2va/`）：`video_pixels.f32`（[1,3,5,64,64] f32，61,440 floats，finite，maxabs 0.77897、rms 0.31191、非全零）；`audio_pcm.f32`（[2,1600] f32，3,200 floats，finite，maxabs 0.6560、rms 0.19012、非全零）；`summary.json`（ok、latent 2/4/4、video_shape、pcm 2ch/1600、stage_ms）；`out.mp4`（ffmpeg mux：H.264 64x64 5 frames + AAC 32 kHz stereo 1600 samples）。
- **Ref2VA**（`results_ref2va/`）：同 shape；video maxabs 1.0 rms 0.65831；audio maxabs 0.5375 rms 0.12241；out.mp4 5,509 B — 與 T2VA 不同，確認 cond rows 進了 packed sequence（S=31）並改變結果。**註：Ref2VA 的 cond rows 位置（rope positions）用的是 phase-46 的 keyframe-style 規則（見 §2 cond rows 缺口的 refs cursor 規則），不是 validated ref2va 的 refs cursor；這是 Phase 48 項目**；本 run 僅驗證 cond rows 真實 weight 路徑（embed_batch(0)/(1)、segments、labels、mod table）可以跑完且不 crash。

### 4.6 事故 / 停止情況

1. **第一次 T2VA run 的 host segfault（rc 139）+ dmesg engine reset（bcs, 0→1）** — 停止 GPU 工作、靜態分析（log 因 stdout 緩衝遺失，先讀 dmesg + VRAM poll）：segfault at libc（`mov eax,[rdi-8]` = glibc free 檢查 chunk header）；VRAM 顯示 stage D（audio decode 之後）時 heap 已被破壞。Root cause：`PinnedStaging::~PinnedStaging` `std::free(host_ptr_)` on `sycl::malloc_host`(USM) pointer — `HostAudioVaeAdapter::alloc_workspace` 的 local `VmmStagingAllocator`（`staging_.init` = `sycl::malloc_host(4 MiB)`）被 destruct → `~VmmStagingAllocator`（empty）→ `~PinnedStaging` → std::free → heap corruption → 稍後 glibc free crash。engine reset（bcs）是 host process 死後 in-flight GPU copy kernel fault（Faulted Address 0x0000c001ffd40000）之次生結果。**修**：`PinnedStaging::~PinnedStaging` 在 `q_` -known 時 `sycl::free(ptr, *q_)`；adapter 在 `alloc.release(*q_)` 後才讓 allocator 死亡。
2. **VRAM 28,986 MiB（> 28 GiB）於修正後第一次成功 run（runner_2）**：measured TE plan 顯示 27.70 GiB（plan(6144)）而不是 24.62 GiB — `HostTextEncoderAdapter::probe` 每次 `open_and_probe` 重設 `cfg_`，prepare() 的再 probe 清掉 `set_max_seq_len(256)`。**修**：adapter 記 hint 並在 probe 後重套 → 之後 plan 24.62 GiB、peak 25,706 MiB。
3. **Ref2VA 第一次跑成 T2VA**（`make_pipeline_config` 沒把 spec 的 cond 欄位 copy 到 PipelineConfig）→ 修（`cond_video_latent/numel/t/h/w/sub_index`、`cond_audio_*`）；再跑 Ref2VA 才真的 cond active（outputs 不同）。
4. **`SyntheticModelSpec` cond 欄位型別/numel**：補 `cond_video_numel`/`cond_audio_numel`/`cond_video_sub_index`（vector → cfg pointer+numel）。
5. **SRT/CMake SYCL build 的 include 陷阱**（靜態時就遇到，非 GPU）：icpx 下 `namespace sycl { class queue; }` forward decl 與 oneAPI 衝突；`xpu-pipeline-integration/include/sycl/sycl.hpp` stub 的 self-include 導致 `namespace sycl` 未定義。已修（見 §2.3）；`xpu-pipeline/tests/sycl_src` 編譯 rc 0。

**沒有** crash / OOM / timeout / Oops / SSH 無反應 / zombie 除了上述第一次 run 的 segfault+reset；**沒有連續盲試**：首次 crash 後先靜態分析+修；之後每次 run 都 gated（前後 dmesg/xpu-smi/zombie/containers + timeout + VRAM poll）。

---

## 5. 剩餘 / Phase 48

1. **Ref2VA/FL2VA 的 validated cursor 規則**：`p6_rope_positions_segments` 只實作 keyframe-style `cond_t = text_len + FRAME_RESCALE*sub_index` 與 RefAudio `cursor=text_len`；validated `p6_layout.PackedLayout(refs=...)` 的 refs cursor 依 ref block 前進（image +1、audio +rt、video +max(rt, t_spans)；RefVideo ref_img 與 ref_audio 交錯；`ref_img` 用 ref 自己的 h/w frame grid、`ref_audio` 用 ref 自己的 w extremes）→ refs positions 目前與 validated 不一致（host parity 量到 maxabs 4.667，列 Phase 48）。FL2VA keyframe `sub_index` 的 resolved_frame_index 與 owner 的 frame 語意要對齊。
2. **cond rows 真 weights parity（gold 對照）**：本階段只驗證可跑通（Ref2VA gated PASS、outputs 非零/finite/與 T2VA 不同）；對 gold 的 relL2 與 phase-39/44 的 5.9e-4 一樣需要 gold ref（CPU/GPU），列 Phase 48。cond rows 的 `cond_video` 幾何需為 target video rows 的整數倍（P6DiTBackend 驗證；`T_c=1` 在 target latent_t=2 會被拒，「whole number of cond latent blocks」）→ 記錄。
3. **DiT stage B1 timer** 不含 DiT open（14.3 s）與 stage load 前的 configure；若要 per-stage 真實 wall 需再細分（stage_ms 只計 forward loop，屬 phase-42 原有 timer 語意）。
4. **Video VAE encoder / 其他 VAE encode paths** 未在 GPU 跑（Stage A/B 不需要 encoder；Ref2VA 走 cond latents 直接給）；audio VAE encode adapter（`IAudioVaeEncoder` seam）仍只有 placeholder。
5. **STAGE C/B2（two_pass）** 仍空；**reuse_kv** 未用；**sparse R2 / attention / fusion** 沒接進 pipeline（attention/fusion stub 仍 Host 佔位）；long context 未做。
6. **owner-independent E2E**（輸出與 owner/gold 的比較、audio decode fast path（BF16 VAE fastpath）關閉確認、mp4 的 A/V 同步/語意檢查）。
7. **`xpu-pipeline-integration` 的 CMake SYCL path**：`CXX=icpx -DXPU_BUILD_SYCL=ON` 下 host libs（xpu_pipeline / pipeline_integration / vmm / conditioning / elementwise）沒被加 `-fsycl`，building real-device pipeline 時需要這些 TU 與真 SYCL 統一編譯（本階段 smoke 以手動 icpx -fsycl 編 `*_real.o` 繞過；應在 CMakeLists 修正：SYCL 模式加 `-fsycl` 或 build target 分流）。`xpu-cli-runner`/`run_integration` 的 real path 也未呼叫 `pipeline.bind_queue(q)`（目前只有 smoke driver 有）；`--use-real-modules` CLI 仍 `sycl::queue q;` local（dangling bind）→ Phase 48 修。
8. **`plan_device_bytes` 的 S/M**：pipeline prepare 用 `max_seq_len = length/4`（latent frames）當 S 傳給 DiT plan（與實際 S=text+audio+video different; 影響小 20 GiB vs 19.83 GiB）；應改傳實際 packed S 上界（text_len+cond+audio+video）與 M 上界（4）。
9. **memory / pinned staging cleanup**：`VmmStagingAllocator` 若未 release 會 leak pinned host 4 MiB（adapter 已 release）；其他 adapter 使用該類別的地方請 sim. check。
10. **`/tmp/xuan-xpu-p47` 保留**（若清：`rm -rf /tmp/xuan-xpu-p47`）；`/tmp/xuan-xpu-p46` 未動（p6build 原版）。
11. **`p6_release_weights` 是 p6_dit.cpp 的 additive 函式**（validated 模組檔新增；不動 math/load）；如上游 p6 版本更新要合併（patch `xpu/phase47/patches/p6_dit.cpp.patch` / `work/p6_dit.cpp`）；`p6_close` 保持原樣。
12. **P6 的 audio tail 真 weights 已跑**（S=23、audio rows=4、audio velocity out 寫至 `v_pred_audio` views；sampler euler 真的步進 audio stream：audio output 非零——phase 47 確認了 pipeline → adapter → P6 audio tail/velocity → sampler → audio VAE decode → PCM 全線）。但 audio stream 的語意 parity（對 gold）同 #2。

---

## 6. 交付物 / repo 佈局

- `XPU_PORT_PHASE47.md`（本檔）
- `xpu/phase47/patches/`（對 `/tmp/xuan-xpu-p46/snap` 的 `patch -p1` clean，除 p6）：
  - `p47_all_clean.patch`（18 檔合併，p6 除外）＋每檔 patch（`xpu-pipeline_*`、`xpu-pipeline-integration_*`、`xpu-vmm-staging-allocator_src_vmm_staging_allocator.cpp.patch`）
  - `p6_dit.cpp.patch`（additive `p6_release_weights`；對 repo `xpu/phase6/p6_dit.cpp` `git apply --check -p1` rc 0）
  - `p47_cond_ref_data.hpp`（cond rows reference data）、`dry_run.log`
- `xpu/phase47/work/`：最終 19 檔（xpu-pipeline/{include,src,tests/sycl_src}、xpu-pipeline-integration/{include,include/sycl,src,tests}、xpu-vmm-staging-allocator/src）+ `p6_dit.cpp`
- `samples/p47_standalone_sample/`：
  - `p47_standalone_smoke.cpp`、`p47_run_smoke.sh`、`gen_cond_ref.py`、`tools/plan_probe.cpp`
  - `logs/`（48 檔）：`smoke_t2va_runner.txt`/`_runner_2`/`_runner_3`/`_runner_4`、`smoke_ref2va_runner.txt`/`_runner_2`、`smoke_{t2va,ref2va}_{pre,post,run,vram_poll}.txt`、`configure_{host47,real47,sycl47,asan47}.txt`、`build_{host47,real47,sycl47,asan47}.txt`、`ctest_{host47,real47}.txt`、`p43_dit_adapter_test47.txt`、`p43_real_adapters_test47.txt`、`te_run_tests47.txt`、`asan47_run.txt`、`sycl_compile_*47.txt`、`plan_probe47.txt`、`link_smoke47.txt`、`build_smoke_obj47.txt`、`md5_p47_files.txt`、`results47.json`
  - `results_t2va/`：`out.mp4`、`video_pixels.f32`、`audio_pcm.f32`、`summary.json`
  - `results_ref2va/`：同上（各自）
- B70 `/tmp/xuan-xpu-p47/` **保留**：`snap/`（+ `build_{host47,real47,sycl47,asan47}`）、`patches47/`、`logs/`、`bins/`、`obj47/`、`p6build/`（src + build/libp13bdit.so 重建）、`out_t2va/`、`out_ref2va/`、`tools/`。`/tmp/xuan-xpu-p46` 未動。
- **沒有 commit**；沒有動 bot-2；沒有動 phase 1–46 舊檔（只新增 `xpu/phase47/`、`XPU_PORT_PHASE47.md`、`samples/p47_standalone_sample/`）。

---

## 7. 結論 / 下一步

- Phase 47 的 standalone pipeline 主體（TE → DiT → Stage D decoders）**真的經 adapter/stage 在 B70 上用真 weights 跑通**（最小 shape、T2VA 與 Ref2VA 皆 PASS；單 process/單 in-order queue、timeout 300 s、VRAM peak 25.7–25.8 GiB < 28 GiB、gate resets 不變、Oops 0、zombie 0、容器 healthy、GPU idle）；stage plan 為 measured（TE 24.62 / DiT 19.83 / video decoder 9.05 / audio VAE 0.56 GiB；required 25,476.6 MiB fits），TE 與 DiT 分階段 load/free（+ p6 weights 由 additive `p6_release_weights` 於 stage 邊界釋放），host-stub/sycl-allocator/PCM host-visible/cond rows/CFG/audio velocity 等 wires 皆有 host tests（342 + 39 assertions、23/23、24/24、TE 5/5、ASan 0 errors、SYCL compile rc 0）。
- 本階段發現並修正 **3 個真 GPU 路徑 bug**：`PinnedStaging` `std::free` of `sycl::malloc_host`（第一次 gated run segfault + bcs engine reset 0→1；修後不再）、TE `max_seq_len` hint 被 probe 重設（首次修正後 run 的 VRAM 28.99 GiB > 28 GiB；修後 25.7 GiB）、audio latent layout（`decode_comfy`）；另 TF 欄位/CMake icpx include 等。
- **Phase 48 第一件事**：(a) refs/FL2VA validated cursor 規則與 cond rows 的 gold parity（本階段只驗證跑通/非零）；(b) `p6_layout` 對 gold 的 relL2（T2VA S=23 對 gold）；(c) CMake SYCL path / bind_queue / CLI runner 的 real path 收尾；(d) 真 weights 長 seq / 完整 pipeline（Stage C/B2、reuse_kv、attention/fusion、audio encode）；(e) owner-independent 輸出與 A/V 語意檢查。
