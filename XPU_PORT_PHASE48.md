# XPU 第四十八階段：Standalone CLI real path／owner-independent 輸出、CMake SYCL path／bind_queue、refs/FL2VA validated cursor 與 cond rows parity、gated CLI sample（Phase 48，item 136）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）· B70 `/tmp/xuan-xpu-p48`（保留供核對，本階段結束未清）
前置：`XPU_PORT_PHASE47.md`（standalone pipeline 整合、stage 分階段 load/free、measured plan、real-module injection、cond rows parity kf 全等而 refs cursor 列 Phase 48、gated 最小 T2VA/Ref2VA sample PASS）。

**本階段一句話**：在 B70 `/tmp/xuan-xpu-p48`（**沒有動 bot-2、沒有 commit**）把 **refs/FL2VA validated cursor 規則** 真正實作進 `p6_rope_build`（`RefImage` +1、`RefAudio` +rt、`RefVideo` `max(rt, t_spans)`；`CondVideo` keyframe `cond_t = text_len + refs_advance + FRAME_RESCALE*sub_index`；`CondAudio` keyframe audio；target audio/video 放在 refs cursor 之後），把 cond rows 幾何改成 validated 的 per-block T（cond video block 有自己的 T_c，cond audio block 有自己的 T；phase 46/47 只能 target-shaped block），新增 `p6_layout.py` 對照的 **7 個 cond parity case**（kf0/kf2/refs + 新 kf_audio/refs2/refs3/kf_audio_only；positions 全部 maxabs ≤ 3.3e-9、cos/sin ≤ 4.0e-7、mod segments 全等）→ **dit adapter test 416/416**；把 **CLI real path** 收尾（phase 47 的 `xpu-cli-runner --use-real-modules` 是 function-local `sycl::queue` dangling bind，本階段修成 runner-owned in-order queue、`--dump-video/--dump-audio/--dump-summary/--dump-text-embed`、`--seed-initial-latent`、`--te-max-seq-len`、`--cfg/--denoise/--shift-v/--shift-a/--dense-steps/--lock-audio`、`--cond-video-latent/--cond-audio-latent/--ref-cond-dummy`（validated refs layout）、`--print-plan`、`--preflight-only`、absolute path 保留），補 **CMake SYCL path**（icpx 下 pipeline/integration/cli/vmm libs 加 `-fsycl`；新增 `xpu_dit_p6_sycl_runtime` OBJECT + `XPU_P13BDIT_LIB` 連結；SYCL 版 TE/vmm target 自動優先用真 SYCL 版）與 **stage buffer allocator 的 queue 綁定**（SyclStageBufferAllocator 仍由 `Pipeline::prepare(q_)` 綁定，CLI 的 queue 由 runner 持有、在 pipeline 之後才 destroy），**新增 CLI 的 `--preflight-only` partition（host probes + measured plan，不開 device）**。**host：ctest 23/23、real-modules ctest 24/24、TE 5/5、dit adapter 416/416、real adapters 39/39、CLI runner test 78/78、ASan 416/416 0 errors、SYCL build（icpx -fsycl）xpu_cli_runner rc 0（含 libp13bdit/sycl/dnnl）**。**gated GPU（新 CLI real path，6 次 run + 2 次 preflight-only）**：T2VA minimal（`--frames 8`→ CLI snaps to 22 frames → latent_t=5, h=w=4, steps=1, cfg=1；S=11+2*5+5*4=41）PASS（VRAM peak **25,838 MiB < 28 GiB**、video [1,3,17,64,64] finite maxabs 0.8214 rms 0.2357、audio 2×4000 finite maxabs 0.5329 rms 0.1166、out.mp4 10,458 B、dump files 齊；gate resets 1→1、Oops 0→0、zombies 0→0、owner 容器 healthy）；**repeat 2 次 bit-identical**（video/audio f32 與 out.mp4 的 md5 相同）；**Ref2VA（`--ref-cond-dummy`，validated refs layout：RefImage + RefAudio T=2 + RefVideo vt=1 rt=1 → segments [text|RefImage|RefAudio|RefVideo|audio|video]，S=55）PASS**（VRAM 25,838 MiB；video maxabs 1.0 rms 0.5223、audio maxabs 0.2973 rms 0.0639，與 T2VA 不同 → cond rows 真的進了 packed sequence；gate resets 1→1）；第 3 個 prompt（TE gold prompt）走 CLI：text_embed dump（31×5376，host tokenizer 是 byte-level tokenizer → 與 p36/37 gold token ids [64,8251,…] 7 tokens 不同 → **TE gold relL2 對照列 Phase 49 缺口**）。全程單 process/單 in-order queue、timeout、每次 run 前後 dmesg/xpu-smi/zombie/container gate；**本階段 0 事故**（沒有 crash/timeout/reset/Oops/zombie）。**整體狀態：B70 開機、GPU idle、owner 容器 healthy、0 zombie、dmesg Engine reset 1（baseline 1，全部 run 1→1）、Oops 0。**

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **Snapshot / 基準** | B70 `/tmp/xuan-xpu-p48` = `/tmp/xuan-xpu-p47/snap`（Phase 47 最終樹）複製而來（**沒有動 bot-2、沒有 commit**）。所有 Phase 48 edits 在其上做；`p48_all_clean.patch`（14 檔，對 `/tmp/xuan-xpu-p47/snap` 的 `patch -p1 --dry-run` **14 檔全 clean**，`apply` 後與 p48 樹逐位元相同）；`p48_cond_ref_data.hpp` 為新檔（generated）。全程 **沒有 commit**。 |
| **refs/FL2VA validated cursor 規則（dit_adapter.cpp）** | `p6_rope_build` 改寫為 validated `p6_layout.PackedLayout` 語意：**refs** cursor 從 `text_len` 起、`RefImage` +1、`RefAudio` +rt、`RefVideo` +`max(rt, t_spans)`；**keyframe** `CondVideo`/`CondAudio` 用 `cond_t = text_len + refs_advance + FRAME_RESCALE*sub_index`（`audio grid` 的 w pinned 到 target frame grid extremes）；**target audio/video** 放在 `text_len + refs_advance`（= refs cursor 最後值）；`text_len=0` 或無 cond 時退化回 phase 46 的 T2VA [text|audio|video]。`H3SegmentKind` additive：`RefVideo=5`、`RefImage=6`、`CondAudio=7`（舊 code 不變）。 |
| **cond rows 幾何（validated per-block T）** | P6DiTBackend 的 cond-video block 不再要求 target-shaped（`cr_v % video_r == 0`，phase 46/47 限制）：改成 per-segment `T_c = video rows / frame_rows`，`p6_patchify_video(..., T_c, ...)`；cond audio 也 per-segment `T_b = rows/2`（`p6_pack_audio`），`cond_video_numel` 驗證改為 `sum(T_c)*frame_rows*96`。這讓 validated layout（ref image 1 frame block、ref video vt、ref audio rt 混合）在 target `latent_t=5`（CLI 22 frames）也能跑（Ref2VA CLI run 就是這樣）。 |
| **cond rows parity（host，CPU，vs p6_layout.py + owner torch CPU，唯讀）** | 原本 3 個 case（kf0/kf2/refs）**positions/cos/sin 全部 strict**（refs 由 maxabs 4.667 → **3.333e-9**、cos 4.0e-7、sin 2.4e-7；kf0 0、kf2 3.3e-9）。新 generator `gen_cond_ref48.py` + `p48_cond_ref_data.hpp` 加 4 case：**kf_audio**（CondVideo sub_index=2 + CondAudio sub_index=2）、**refs2**（RefImage + RefVideo vt=2 rt=2 + RefAudio T=3）、**refs3**（RefVideo vt=1 rt=0 + 2×RefImage）、**kf_audio_only**（CondAudio only, sub_index=1）→ positions maxabs 0.0（refs2/refs3）或 kf 0、cos/sin ≤ 4.8e-7、rows/S/M/tvals（maxabs 1.287e-8）/mod segments 全等。**7 cases 全 PASS**。 |
| **CLI real path 收尾（xpu-cli-runner）** | (1) **queue lifetime**：phase 47 的 `inject_modules` 用 function-local `sycl::queue q; ... pipeline.bind_queue(q)` → q 在 return 後 dangling（pipeline 存的是 non-owning pointer）；本階段改成 `CLIRunner::RunnerQueue`（in-order queue）member，宣告在 `pipeline_` **之前**（reverse destruction order → queue 比 pipeline 晚 destroy）。queue 用 `sycl::property::queue::in_order()`（實測 default queue is_in_order=0 -> in-order 1）。(2) **spec propagation**：`SyntheticModelSpec` 補 `ref_blocks`；real_spec 帶 `denoise/cfg/shift_v/shift_a/dense_steps/lock_audio/seed_initial_latent/te_max_seq_len/dump_*`。(3) **`make_pipeline_config`** 帶 `seed_initial_latent`、cond video/audio（phase-47 pair）與 `ref_blocks`（validated refs layout）。(4) **dump paths** `set_output_dump_paths` + 新 `set_text_embed_dump_path`（`last_text_embed()`/`last_text_len()` additive accessor）→ CLI `--dump-text-embed`。(5) **flags**：`--dump-video/--dump-audio/--dump-summary/--dump-text-embed`、`--seed-initial-latent`、`--te-max-seq-len`、`--cfg/--denoise/--shift-v/--shift-a/--dense-steps/--lock-audio`、`--cond-video-latent/--cond-audio-latent`（raw f32 檔）、`--ref-cond-dummy`（validated refs layout 合成塊）、`--print-plan`、`--preflight-only`；**join_path 遇絕對路徑保留**（tokenizer 檔可指到 owner vendor 目錄）。(6) `#include "host_modules.hpp"` 在 file scope（匿名 namespace 外；否則 xpu_pipeline 命名空間被 nested）。(7) `CLIRunner` ctor/dtor 移到 .cpp（`unique_ptr<RunnerQueue>` 需完整型別）。(8) **preflight-only**：init+prepare 後印 `stage_plan_summary`、檢查 budget（fit + 每 module < 28 GiB）→ 不 run、直接 success（fail-closed：plan 不 fit 或 ≥28 GiB 就拒絕）。 |
| **CMake SYCL path（icpx -fsycl）** | xpu-pipeline / xpu-pipeline-integration / xpu-cli-runner / xpu-vmm-staging-allocator：在 `CXX_COMPILER_ID` = Intel/IntelLLVM 時加 `-fsycl`（compile；pipeline/integration/cli 也加 link）→ host build（g++）完全 no-op（原 23/23、24/24、416/416、39/39、78/78 不變）。新增 `xpu_dit_p6_sycl_runtime` OBJECT target（`tests/sycl_src/dit_p6_sycl_runtime.cpp`，`-DP6DIT_USE_P13B_FP=1`；`XPU_BUILD_SYCL=ON` 或缺省開）＋ `XPU_P13BDIT_LIB`（prebuilt libp13bdit.so 路徑）→ CLI 連結 object + `-lp13bdit` + rpath。integration 在 SYCL 下改 link `xpu_qwen3vl_encoder_sycl` 與 `xpu_vmm_staging_allocator_sycl`（新 SYCL target）。`XPU_CLI_USE_REAL_MODULES=ON` 的 compile definition 從「target 未建立前」移到 add_library 後並設 PUBLIC（原本 option ON 會 configure error）。**SYCL configure rc 0、`make xpu_cli_runner` rc 0**；`ldd` 顯示 libp13bdit.so、libsycl.so.9、libdnnl.so.3；`nm` 有 `p6dit_runtime` W（runtime TU 生效）。 |
| **bind_queue / stage allocator queue 綁定** | `Pipeline::bind_queue(q)` 仍然是 caller 持有 queue 的 non-owning pointer（API 不變）；CLI 用 runner-owned queue 修正 lifetime。`prepare()` 仍以 `static thread_local SyclStageBufferAllocator sycl_alloc(q_)` 綁到 stage manager（`alloc = sycl::malloc_device` / `free = sycl::free`），host-stub path 用 `HostStubStageBufferAllocator`。`set_stage_buffer_allocator` path 不變。 |
| **Host 驗證（CPU-only）** | host build（`XPU_BUILD_SYCL=OFF`、`XPU_PIPELINE_USE_REAL_MODULES=OFF`）：configure rc 0、build rc 0、**ctest 23/23 passed**；real-modules build：build rc 0、**ctest 24/24 passed**；TE `tests/run_tests.sh` **ALL HOST TESTS PASS（5/5）**；`xpu_p43_dit_adapter_test` **416 assertions（0 failed）**（phase 47 344 + phase 48：4 個新 cond parity case 約 48 + pipeline ref_blocks 13 + 其他）；`xpu_p43_real_adapters_test` **39 assertions（0 failed）**；`xpu_cli_runner_test` **78 assertions（0 failed）**（63+5 existing + phase 48 flags/ref_cond_dummy/preflight-only）；**ASan build（-fsanitize=address）adapter test 416/416、0 ASan errors**；SYCL build（icpx -fsycl）xpu_cli_runner rc 0。 |
| **gated GPU CLI sample** | 見 §4：**preflight-only ×2 PASS**（T2VA / Ref2VA；measured plan TE 25,215.3 MiB、DiT 20,304.4 MiB、video VAE 9,269.5 MiB、audio VAE 579.1 MiB；max_stage 25,217.9 MiB；required(+256 MiB) 25,476.6 MiB；fits=1 stages=3；無 device run）；**T2VA run1 PASS**（VRAM peak 25,838 MiB；wall 109.6 s；stage_ms A=48,340、B1=3,937、D=0（dump 時）、CLI timing mux=42,363；video [1,3,17,64,64] finite maxabs 0.8214 rms 0.2357；audio 2×4000 finite maxabs 0.5329 rms 0.1166；out.mp4 10,458 B；dump 齊）；**T2VA run2 PASS 且 bit-identical**（video_pixels.f32 md5 93276666…、audio_pcm.f32 md5 73abd4c8…、out.mp4 md5 591b4168… 皆與 run1 相同）；**Ref2VA run1 PASS**（`--ref-cond-dummy` valid refs layout → S=55；VRAM 25,838 MiB；video maxabs 1.0 rms 0.5223、audio maxabs 0.2973 rms 0.0639；out.mp4 13,012 B；與 T2VA 不同）；**te_gold prompt run PASS**（text_embed dump 666,624 B = 31×5376；`--dump-text-embed`）；**`--seed 42` runs ×2 PASS 且 bit-identical**（VRAM 25,706 MiB；md5 4b863029…/6be729d1…/3b927619…；與 seed=0 固定 pattern run 不同）；全部 gate：**resets 1→1、Oops 0→0、zombies 0→0、owner 容器 healthy、rc=0、GATE PASS**。 |
| **owner-independent 輸出** | 由 **CLI** 產生 `out.mp4`（ffmpeg H.264 64x64 17 frames + AAC 32 kHz stereo 4000 samples）＋ `video_pixels.f32`、`audio_pcm.f32`、`summary.json`、`text_embed.f32`（最後者 te_gold 檔）——全部經 pipeline → HostMux（ffmpeg subprocess）與 host-visible copy，**不呼叫 owner ComfyUI/torch runtime**（owner 只用於 gold 資料）。output 檔 shape/finite/非全零全部通過；`--allow-fallback` 仍預設 false（fail-closed；pipeline 的 allow_fallback path 不變）。 |
| **owner gold parity（T2VA relL2）** | **未完成（列 Phase 49 + blocker）**：本階段拿來比的是 p36/37 的 **TE gold**（prompt "a cat sitting on a wooden chair"、gold token_ids 7 tokens、hidden_f32 [7,5120]）；但 CLI 的 host tokenizer（`xpu_missing::QwenTokenizer`）是 **byte-level**（"hello world"→11 tokens；此 prompt→**31 tokens**）而 gold token ids 是真正的 Qwen BPE（[64,8251,11699,389,264,22360,10496]）→ tokenization 不一致，**不能算 TE relL2**（偶然比對 ours row0 vs gold row0 得 1.1e-3 但不可信，只是兩者第一個 token 都是 64 'a'）。**owner ComfyUI gold 端到端 T2VA 未跑**（本階段時間/安全考量：owner ComfyUI 需另起 process + 模型載入，未嘗試；gold parity 完整版列 Phase 49）。已做的是 **cond rows parity vs validated p6_layout.py（CPU torch，唯讀）7 cases 全等**（component parity）。 |
| **B70 狀態** | 開始（18:04 CST）：uptime 2 days 1:24、GPU idle（xpu-smi 228–415 MiB 浮動 noise）、owner 容器 healthy、zombie 0、dmesg Engine reset **1**（baseline）、Oops 0。結束（18:39 CST）：uptime **2 days 1:59（連續、無 reboot）**、GPU idle（xpu-smi current 228 MiB，util 0）、owner 容器 healthy、zombie 0、dmesg Engine reset **1**（全部 run 1→1）、Oops **0**。**沒有停/重啟 owner 容器；沒有改 owner venv / `~/h3-intel` / 系統套件。** |
| **B70 `/tmp/xuan-xpu-p48`** | **保留供核對**：`snap` = `/tmp/xuan-xpu-p48`（最終樹 + `build_host48`/`build_real48`/`build_sycl48`/`build_asan48`）、`_p6build`（`/tmp/xuan-xpu-p48_p6build`：p6/p13b sources + prebuilt `libp13bdit.so`）、`logs`（`/tmp/xuan-xpu-p48_logs`）、`out`（`/tmp/xuan-xpu-p48_out/{t2va,t2va_r2,ref2va,te_gold}`）、`patches`（`/tmp/xuan-xpu-p48_patches`）、`/tmp/p48tmp`（tools）。若要清：`rm -rf /tmp/xuan-xpu-p48 /tmp/xuan-xpu-p48_logs /tmp/xuan-xpu-p48_out /tmp/xuan-xpu-p48_p6build /tmp/xuan-xpu-p48_patches /tmp/p48tmp`（**本階段沒有清**）。`/tmp/xuan-xpu-p47` 沒動；`/tmp/xuan-xpu-p46` 沒動。 |
| **交付物** | `XPU_PORT_PHASE48.md`（本檔）、`xpu/phase48/patches/`（每檔 patch + `p48_all_clean.patch`（a/ b/ 前綴、對 phase-47 snapshot clean）+ `p48_cond_ref_data.hpp` + `dry_run.log`）、`xpu/phase48/work/`（最終 15 檔）、`samples/p48_cli_standalone/`（`logs/`（56 檔：configure/build/ctest/asan/TE/dit adapter/real adapters/CLI test/md5、preflight ×2、t2va_run1/2、t2va_seed42_run1/2、ref2va_run1、te_gold_run1 的 runner/run/pre/post/vram_poll）、`results_t2va/`、`results_ref2va/`、`results_te_gold/`、`tools/`（`gen_cond_ref48.py`、`p48_cli_gate.sh`、`cli_args_t2va.sh`））。**沒有 commit。** |

---

## 1. Snapshot 與基準

- B70：`cp -a /tmp/xuan-xpu-p47/snap /tmp/xuan-xpu-p48`（Phase 47 最終樹；md5 與 `xpu/phase47/work/*` 一致）。所有 Phase 48 修改在其上做；原始檔備份在 `/tmp/xuan-xpu-p48_base_backup`（15 檔）。
- `p48_all_clean.patch`：14 檔（`xpu-cli-runner/{include/cli_runner.hpp,src/cli_runner.cpp,tests/test_cli_runner.cpp,CMakeLists.txt}`、`xpu-pipeline/{include/module_interfaces.hpp,include/xpu_pipeline.hpp,src/xpu_pipeline.cpp,src/dit_adapter.cpp,CMakeLists.txt}`、`xpu-pipeline-integration/{include/pipeline_integration.hpp,src/pipeline_integration_main.cpp,CMakeLists.txt,tests/test_p43_dit_adapter.cpp}`、`xpu-vmm-staging-allocator/CMakeLists.txt`）；`patch -p1 --dry-run` 對 `/tmp/xuan-xpu-p47/snap` 14/14 clean（`patches/dry_run.log`）；實際 apply 到一份 phase-47 snapshot 後與 p48 樹逐位元相同（p48_cond_ref_data.hpp 為新檔，以獨立檔案交付）。
- 新檔：`xpu-pipeline-integration/tests/p48_cond_ref_data.hpp`（generated；`gen_cond_ref48.py` 用 owner venv torch CPU 唯讀產生，來源 `/tmp/xuan-xpu-p47/tools/p6_layout_ref.py`）。
- 最終檔 md5：`samples/p48_cli_standalone/logs/md5_p48_files.txt`（dit_adapter.cpp `10d47c29…`、xpu_pipeline.cpp `bd9f917e…`、cli_runner.cpp `f5358727…`、cli_runner.hpp `573c4984…`、test_p43_dit_adapter.cpp `e148ca78…`、p48_cond_ref_data.hpp `6a915ccc…`、xpu_pipeline.hpp `2586ae01…`、module_interfaces.hpp `630a7a7b…`、pipeline_integration.hpp `094463e4…`、pipeline_integration_main.cpp `1e932693…`、xpu-pipeline/CMakeLists.txt `daa23ccd…`、xpu-pipeline-integration/CMakeLists.txt `750e1648…`、xpu-cli-runner/CMakeLists.txt `82df988e…`、xpu-vmm…/CMakeLists.txt `f7e7903e…`、test_cli_runner.cpp `c062ea22…`、SYCL xpu_cli_runner `245e3002…`）。

---

## 2. 本階段做的（wiring / parity）

### 2.1 refs / FL2VA validated cursor 規則（`dit_adapter.cpp` `p6_rope_build`）

- 改寫成 validated `p6_layout.PackedLayout` 的兩種布局：
  - **refs**（`RefImage` / `RefAudio` / `RefVideo`）：`refs_cursor = text_len`；`RefImage`（= 1 frame block 的 frame grid at cursor，`+1`）；`RefAudio`（channel-major stereo audio grid `[2*T]` at cursor，`+T`）；`RefVideo`（= 它的 `2*rt` ref-audio rows（`sub_index=rt`）先放（audio grid at cursor，w pinned 到 **ref 自己的** frame grid extremes；以 target h/w 幾何時 extremes = target）→ 再放 `vt` 個 video frame blocks（`_video_t_grid` 從 cursor 起，`video_t_spans`)；cursor `+max(rt, sum(t_spans))`）。
  - **keyframe**（`CondVideo` / `CondAudio`）：`cond_t = text_len + refs_advance + FRAME_RESCALE * sub_index`；`CondVideo` blocks 在 `cond_t + FRAME_RESCALE*blk`；`CondAudio` rows = `cond_t + t`（audio grid，w pinned 到 target frame grid extremes）；`refs_advance` 是全部 refs blocks 的 span 總和（p6_layout 先算 refs cursor 再放 keyframes）。
  - **target** audio/video：放在 `text_len + refs_advance`（`_audio_grid(cursor, audio_t, target extremes)`、`_video_grid(latent_t, frame, cursor)`）。
- `H3SegmentKind` additive enum：`RefVideo=5`、`RefImage=6`、`CondAudio=7`（舊 `Text=0, CondVideo=1, RefAudio=2, Audio=3, Video=4` 不變）。
- `p6_tag_of_kind`：`RefVideo/RefImage` = 0（video）、`CondAudio` = 2（audio）；`p6_make_mod_table` labels：`CondVideo/RefImage/RefVideo` → `max(t_v,0.999)`（tag 0）、`RefAudio/CondAudio` → `max(t_a,1.0)`（tag 2）、`Audio` → `t_a`、`Text` → `t_v`；`RefVideo` 切成兩個 triples（ref audio rows → 1.0/audio 2；video rows → 0.999/video 0）（p6_layout build_t_rows 給 ref_audio/ref_img 兩個 run）。
- `p6_cond_rows_from_segments`：cond rows 包含 `CondVideo/RefImage/RefVideo/CondAudio/RefAudio`；`RefVideo` 的 audio rows 計入 `n_cond_audio`、video rows 計入 `n_cond_video`；audio-only cond layout（只有 `CondAudio`）也把 `cond_video_start` 設在 first cond row（"cond rows must directly follow the text rows" 檢查用）。
- cond latent 幾何（validated per-block T）：
  - cond video：`T_c = 該 segment 的 video rows / frame_rows`；`p6_patchify_video(cond_video + src_off, T_c, h, w)`；`cond_video` 是 segment 順序堆疊的 latent blocks（每 `T_c` frames = `T_c*frame_rows*96` floats）；驗證 `sum(T_c)*frame_rows*96`（不再要求 `cr_v % video_r == 0`）。
  - cond audio：per-segment `T_b = rows/2` 的 `p6_pack_audio(args.cond_audio + src_off, T_b)`；`cond_audio` 是 segment 順序堆疊的 audio latents（每 `T_b*64` floats）。
  - placement（x 的 `[S,5376]`）：`CondVideo/RefImage` → video rows at segment offset；`RefVideo` → video rows 在 segment offset+2*rt（其 audio rows 走 cond-audio 批）、audio rows（embed kind 1）在 offset；`CondAudio/RefAudio` → audio rows at segment offset。
- 註：`RefAudio` 從 phase-47 的「cursor=text_len 的 target audio」改成 validated refs 的「ref 自己的 block」；因此 phase-47 的 legacy CondVideo+RefAudio pair 語意會跟著 validated 規則（cursor 依 RefAudio rt 前進）—— 這是對的方向（phase 47 §4.5 原本註明）。

### 2.2 `PipelineConfig` / pipeline 的 refs blocks（`xpu_pipeline.hpp`、`xpu_pipeline.cpp`）

- `PipelineConfig::RefSpan`（additive）：`kind`（H3SegmentKind code）、`video_latent/numel`、`latent_t/h/w`、`audio_latent/numel`、`audio_t`、`sub_index`；`std::vector<RefSpan> ref_blocks`（empty = 用 phase-47 的 `cond_video_latent/cond_audio_latent` legacy pair；non-empty = 走 validated refs layout）。
- pipeline `run()`：`if (!cfg.ref_blocks.empty())` 建 segments（`[text | keyframe cond blocks | ref blocks | audio | video]`），stack `ref_video_host` / `ref_audio_host` 於 segment 順序 → `cond_video_ptr`/`cond_audio_ptr`；`CondVideo/RefImage` rows=`lt*(lh/2)*(lw/2)`（video block）；`RefVideo` rows=`2*rt + lt*(lh/2)*(lw/2)`（sub_index=rt）；`RefAudio/CondAudio` rows=`2*rt`；再放 target Audio/Video segments；最後 text 段在最前。legacy pair 路徑保持不變（有 `!ref_blocks_active` guard）。
- `SyntheticModelSpec`：`ref_blocks`（同型別）additive；`make_pipeline_config` 複製 `cfg.ref_blocks = spec.ref_blocks`。
- `Pipeline` additive：`last_text_embed()`、`last_text_len()`、`set_text_embed_dump_path(path)`；dump block 新增 text embed f32 dump（`[text_len,5376]`；前 5120 欄是 TE hidden、其後 zero-pad；fail-closed）。

### 2.3 CLI real path（`xpu-cli-runner`）

- **queue 修正**：`CLIRunner::RunnerQueue`（nested struct，內含 `sycl::queue q{sycl::property::queue::in_order()}`，只在 `XPU_CLI_USE_REAL_MODULES` 下編；`std::unique_ptr<RunnerQueue> runner_queue_` 宣告在 `pipeline_` **之前**）；`inject_modules` 用 `runner_queue_->q` → `build_and_inject_real_modules_ex(*pipeline_, q, real_spec, &real_handles_->handles, err)` → `bind_queue(q)`；之後 `set_output_dump_paths(...)` / `set_text_embed_dump_path`。**不再有 dangling bind**。
- `CLIRunner` ctor/dtor 移 .cpp（unique_ptr 到 incomplete nested types）；`config()` accessor（測試用）。
- `parse_cli` 新 flags：`--dump-video --dump-audio --dump-summary --dump-text-embed --seed-initial-latent --te-max-seq-len N --cfg F --denoise F --shift-v F --shift-a F --dense-steps N --lock-audio --cond-video-latent PATH --cond-audio-latent PATH --ref-cond-dummy --print-plan --preflight-only`；`join_path` 遇絕對路徑保留（tokenizer 檔可指到 owner vendor 目錄；動作已更新對應的 test 期望）。
- `init()` 先把 cond latents 讀進來（raw f32 檔；cond video 必須是 [24,T,h,w] 整塊、cond audio [32,2,T]）或建 `--ref-cond-dummy` 的 validated refs blocks（RefImage `[24,1,lh,lw]` 0.05、RefAudio T=2 0.02、RefVideo vt=1 0.08 + 其 audio T=1 0.03；lh/w = H/16, W/16）；cfg_ 的 ref_blocks 全部是 cfg_ 自己 storage 的 pointer（copy 後 rebuild，lifetime 到 runner 死）。
- `make_pipeline_config` 帶 `seed_initial_latent`、`seed`（`--seed` → `PipelineConfig::seed`）、`cond_video_latent/numel/t/h/w`、`cond_audio_latent/numel/t`、`ref_blocks`、sampler/flow knobs（denoise/cfg/shift_v/shift_a/dense_steps/lock_audio；原本硬寫 1.0/12.0/3.0/4）。
- **deterministic seed**（`xpu_pipeline.hpp`/`xpu_pipeline.cpp`）：`PipelineConfig::seed`（uint64_t，預設 0）additive；`seed_initial_latent` 時 `seed==0` 用 phase-47 固定 pattern `0.05f*((i%11)-5)`（backward-compat），`seed!=0` 用 splitmix64(seed) 產生的 `[-0.25,0.25)` pattern；相同 seed 重現完全相同的初始 latent（gated：seed42 run1/run2 bit-identical，且與 seed=0 run 不同）。`SyntheticModelSpec::seed` 也 additive 傳遞。
- `run_body`：print_plan 印 measured plan（TE/DiT/video VAE/audio VAE、max_stage、required、fits、stages）與 `stage_transition_log`；`use_real_modules && require_stage_plan_fit` 時 fail-closed gate（`!fits` 或任一 module plan ≥ 28 GiB → error "stage plan does not fit the safe budget (fail-closed: real-module run refused)"）；`preflight_only` → success、不 run。
- `--preflight-only` 是 gated runner 的 CPU-only 前置檢查：`init`(configure+inject+bind_queue) + `prepare`（host probes + measured plan）→ 印 plan → exit 0/非 0。**本階段 preflight ×2（T2VA/Ref2VA）都在 gate 下 PASS，無 device run**（xpu-smi 無變化、resets 1→1）。

### 2.4 CMake SYCL path 與 bind_queue

- `xpu-pipeline/CMakeLists.txt`：`$<$<CXX_COMPILER_ID:Intel,IntelLLVM>:-fsycl>` 到 `xpu_pipeline`（compile + PUBLIC link）；`XPU_BUILD_P6_SYCL_RUNTIME`（`XPU_BUILD_SYCL` 時自動 ON）→ `add_library(xpu_dit_p6_sycl_runtime OBJECT tests/sycl_src/dit_p6_sycl_runtime.cpp)` + `-DP6DIT_USE_P13B_FP=1`（icpx 時 `-fsycl`）；`XPU_P13BDIT_LIB` cache var。
- `xpu-pipeline-integration/CMakeLists.txt`：`-fsycl` genex（host lib + `xpu_p43_dit_adapter_test`）；real-modules 在 SYCL 下：`xpu_qwen3vl_encoder_sycl` 取代 `xpu_qwen3vl_encoder_host`、加 `xpu_vmm_staging_allocator_sycl`。
- `xpu-vmm-staging-allocator/CMakeLists.txt`：新 `xpu_vmm_staging_allocator_sycl`（`XPU_BUILD_SYCL` 或 icpx 時）。
- `xpu-cli-runner/CMakeLists.txt`：`XPU_CLI_USE_REAL_MODULES` 的 compile definition 移到 add_library 後、PUBLIC；`-fsycl` genex；`if(TARGET xpu_dit_p6_sycl_runtime)` → link object + `${XPU_P13BDIT_LIB}` + `BUILD_RPATH/INSTALL_RPATH` 到該 lib 目錄。
- `xpu_dit_p6_sycl_runtime` OBJECT 只有在 SYCL build 才建（host build 不變：`p6dit_runtime` weak nullptr → 仍 fail-closed 訊息；`xpu_pipeline_integration_host` 在 host build 仍 link `xpu_qwen3vl_encoder_host`/`xpu_vmm_staging_allocator_host`）。
- **bind_queue / stage allocator**：`Pipeline::bind_queue(q)` API 不變（non-owning `sycl::queue*`）；`prepare()` 在 `q_` 非空時 `static thread_local SyclStageBufferAllocator sycl_alloc(q_)` → `stage_mgr.set_allocator(...)`（`sycl::malloc_device`/`sycl::free`）；host-stub path 用 `HostStubStageBufferAllocator`。CLI 的 queue 由 `CLIRunner` 持有（declared before pipeline_）→ 沒有 dangling。`pcm_allocator`/`set_stage_buffer_allocator` 不變。

### 2.5 沒改的東西

- DiT 數學/參數：`p5_dit_run.cpp`、`p13b_dit.cpp`、`p6_dit.cpp` 的 load/forward **未改**（`p6build/src` 照 phase-46/47；`libp13bdit.so` 沿用 `/tmp/xuan-xpu-p47/p6build/build` 複製到 `/tmp/xuan-xpu-p48_p6build`，md5 `67fefaa9…`，含 p6_release_weights）。
- VAE/TE/av-vd 模組內部、`-fno-strict-aliasing`、p6_last_error、PinnedStaging 修正（phase 47）都照舊。
- host-stub path 的 phase-42 行為與既有 host tests 的行為不變（除 CLI `join_path` 絕對路徑行為：對應 test 期望已更新）。

---

## 3. Host 驗證（CPU-only）

| 檢查 | 指令 | 結果 |
|---|---|---|
| host configure/build | `cmake -S . -B build_host48 -DXPU_BUILD_SYCL=OFF -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON -DXPU_VAE_USE_ONEDNN=OFF`（source oneAPI setvars）→ `make -C build_host48 -k -j16` | **rc 0 / rc 0**（0 errors） |
| host ctest | `ctest --test-dir build_host48` | **23/23 passed** |
| real-modules configure/build/ctest | `-DXPU_PIPELINE_USE_REAL_MODULES=ON` → make → ctest | rc 0 / rc 0 / **24/24 passed** |
| TE host tests | `cd xpu-qwen3vl-encoder && OUT=… bash tests/run_tests.sh` | **ALL HOST TESTS PASS（5/5）** |
| dit adapter test | `./build_host48/xpu_pipeline_integration/xpu_p43_dit_adapter_test` | **416 assertions, 0 failed**（phase 47 是 344；+72：4 個 cond parity case、pipeline ref_blocks、等） |
| real adapters test | `./build_real48/xpu_pipeline_integration/xpu_p43_real_adapters_test` | **39 assertions, 0 failed** |
| CLI runner test | `./build_host48/xpu_cli_runner/xpu_cli_runner_test` | **78 assertions, 0 failed**（phase 48：flags、ref_cond_dummy 3 blocks、preflight-only） |
| ASan | `-fsanitize=address -fno-omit-frame-pointer` build → adapter test | **416/416, 0 ASan errors** |
| SYCL configure/build（icpx） | `CXX=icpx cmake -S . -B build_sycl48 -DXPU_BUILD_SYCL=ON -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=OFF -DXPU_BUILD_TESTS=ON -DXPU_PIPELINE_USE_REAL_MODULES=ON -DXPU_CLI_USE_REAL_MODULES=ON -DXPU_P13BDIT_LIB=/tmp/xuan-xpu-p48_p6build/build/libp13bdit.so -DCMAKE_CXX_COMPILER=icpx -DCMAKE_CXX_FLAGS=-fno-strict-aliasing -DXPU_VAE_USE_ONEDNN=OFF` → `make xpu_cli_runner xpu_dit_p6_sycl_runtime` | **configure rc 0、build rc 0**；`ldd`: libp13bdit.so、libsycl.so.9、libdnnl.so.3；`nm`: `p6dit_runtime` W、`p6_release_weights` U |
| patch dry-run/apply | `patch -p1 --dry-run < p48_all_clean.patch`（對 /tmp/xuan-xpu-p47/snap）→ apply 到 copy → 比對 | **14 檔 clean**、apply 後與 p48 樹逐位元相同 |

**沒有執行**：owner venv 寫入、容器重啟、`~/h3-intel` 修改。

---

## 4. Gated GPU sample（CLI real path，真 weights）

### 4.1 前置（preflight，全部齊備才跑）

- 模型（owner 唯讀）：`/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/{diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors, text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors, vae/minimax_h3_video_vae_fp16.safetensors, vae/minimax_h3_audio_vae_fp32.safetensors}`；tokenizer `vendor/ComfyUI/comfy/text_encoders/qwen35_tokenizer/{vocab.json,merges.txt}`；`--model-dir` = 模型根、tokenizer 用絕對路徑（phase 48 的 join_path 保留絕對路徑）。
- **CLI preflight-only（`build_sycl48` 的 xpu_cli_runner）**：`[plan] TE 25215.3 MiB, DiT 20304.4 MiB, video VAE 9269.5 MiB, audio VAE 579.137 MiB; max_stage 25217.9 MiB; required 25476.6 MiB; fits=1 stages=3` → `[preflight] prepare ok; plan fits 1; no device run`；gate PASS（resets 1→1、Oops 0→0、zombies 0→0、GPU 228→415 浮動 noise）。`prepare` ≈ 0.9 s。
- **shape**：`--width 64 --height 64 --frames 8 --steps 1 --seed 42 --seed-initial-latent --te-max-seq-len 256`（CLI 的 `snap_frames_17k5(8)` → 22 frames；pipeline `latent_t = length/4 = 5`、latent_h/w=4 → **T2VA S=11+2·5+5·4=41**；video [1,3,17,64,64]、audio 2×4000）。**注意這與 phase-47 smoke 的 `length=8 → latent_t=2 → 5 frames` 不同**：CLI 的 frames 會 snap 到 17k+5（22），所以 latent_t=5、17 frames；這仍是最小 shape（64x64、17 frames、1 step）且 plan 不變（TE 仍 25,215 MiB）。**Ref2VA**：`--ref-cond-dummy`（RefImage [24,1,4,4]、RefAudio T=2、RefVideo vt=1 rt=1）→ segments [text|RefImage|RefAudio|RefVideo|audio|video]，S=11+4+4+6+10+20=55。
- **timeout**：外部 `timeout --signal=KILL 420`（runner `p48_cli_gate.sh`；並沒開 CLI `--timeout`，其 run_with_timeout 的 worker.join 語意不適合 GPU）。
- **模型路徑**：`--dit-model`/`--qwen-model`/`--video-vae`/`--audio-vae` 是相對 `--model-dir` 的 model 子路徑；tokenizer 絕對路徑。

### 4.2 結果（2 preflight + 6 gated run：T2VA×2、T2VA seed42×2、Ref2VA×1、te_gold prompt×1；全部 PASS，0 事故）

| run | 模式 | gate | VRAM peak | 結果 |
|---|---|---|---|---|
| `cli_preflight_t2va_*` | preflight-only（T2VA） | **PASS** `resets 1→1, Oops 0→0, zombies 0→0, rc=0` | —（無 device run） | plan fits=1、stages=3；`[preflight] prepare ok` |
| `cli_t2va_run1_*` | CLI T2VA real path | **PASS** `resets 1→1, Oops 0→0, zombies 0→0, rc=0` | **25,838 MiB** | video [1,3,17,64,64] finite maxabs 0.8214 rms 0.2357；audio 2×4000 finite maxabs 0.5329 rms 0.1166；out.mp4 10,458 B；dump 齊（`summary.json` ok, latent 5/4/4, stage_ms [48340, 3937, 0, 0, 0]）；[timings] configure=0 prepare=887 run=108,676 mux=42,363 total=109,563 ms；transitions A/B1/D 各 loaded/entered/finished；**T2VA PASS** |
| `cli_t2va_run2_*` | CLI T2VA real path（repeat） | **PASS** `resets 1→1 … rc=0` | **25,838 MiB** | **與 run1 bit-identical**（video_pixels.f32 md5 93276666…、audio_pcm.f32 md5 73abd4c8…、out.mp4 md5 591b4168… 相同）；stage_ms [40181, 4171, 0, 0, 0]；[timings] prepare=980 run=98,519 mux=39,813 total=99,499 ms；trace：TE stage load 35,734 ms → TE encode+finish 4,447 → DiT open 14,341 → B1 forward 4,171 → finish 13 → Stage D video decoder staged 18,815 → decode 19,748 → audio VAE staged 598 → audio decode 29 → mux 611 → dump 1（ms，trace 差值）；**PASS** |
| `cli_preflight_ref2va_*` | preflight-only（Ref2VA） | **PASS** `resets 1→1 … rc=0` | — | plan fits=1（同 T2VA） |
| `cli_ref2va_run1_*` | CLI Ref2VA（`--ref-cond-dummy`） | **PASS** `resets 1→1, Oops 0→0, zombies 0→0, rc=0` | **25,838 MiB** | valid refs layout：video [1,3,17,64,64] maxabs 1.0 rms 0.5223；audio 2×4000 maxabs 0.2973 rms 0.0639；out.mp4 13,012 B；summary latent 5/4/4、stage_ms [35119, 4119, 0, 0, 0]；[timings] prepare=746 run=94,093 mux=39,247 total=94,839 ms；outputs 與 T2VA 不同（cond rows 進入 packed sequence）；**Ref2VA PASS** |
| `cli_t2va_seed42_run1_*` | CLI T2VA（`--seed 42 --seed-initial-latent`；seeded splitmix64 pattern） | **PASS** `resets 1→1, Oops 0→0, zombies 0→0, rc=0` | **25,706 MiB** | video [1,3,17,64,64] maxabs 0.7958 rms 0.2414；audio maxabs 0.2804 rms 0.0315；[timings] prepare=963 run=95,174 mux=43,369 total=96,137 ms；md5：audio 6be729d1…、video 4b863029…、out.mp4 3b927619…；**與 seed=0（固定 pattern）run 不同** → seed 有生效 |
| `cli_t2va_seed42_run2_*` | 同上（repeat） | **PASS** `resets 1→1 … rc=0` | （同 run1） | **與 seed42 run1 bit-identical**（md5 6be729d1…/4b863029…/3b927619… 相同）→ seeded deterministic |
| `cli_te_gold_run1_*` | CLI T2VA（prompt "a cat sitting on a wooden chair"）＋`--dump-text-embed` | **PASS** `resets 1→1 … rc=0` | **25,838 MiB** | text_embed.f32 666,624 B = **31×5376**（host tokenizer 為 byte-level 31 tokens）；video maxabs 0.5126 rms 0.2082、audio maxabs 0.1798 rms 0.0514；out.mp4 8,015 B；[timings] prepare=975 run=107,755 mux=43,607 total=108,730 ms；**見 §4.5 gold 缺口** |

### 4.3 時間（trace，run2；與 phase 47 對照）

| 區間 | 時間（ms） | 說明 |
|---|---|---|
| prepare（host probe + plan） | 980 | 不開 device（CLI `--preflight-only` 也證實） |
| Stage A：TE stage load + stage（`malloc_device` 24.62 GiB + TE H2D） | 35,734 | 與 phase 47 同量級（~35.6 s） |
| Stage A：TE encode（11 tokens）+ finish/free | 4,447 | TE encode ~1–4 s、relayout、free |
| Stage B1：DiT staged（p6/p13b open、weights H2D） | 14,341 | 與 phase 47 一致（14.3 s） |
| Stage B1：DiT forward step（S=41?，M=4? 50 blocks + final） | 4,171 | p13b fp path |
| Stage B1：DiT stage finished（`p13b_close`+`p6_release_weights`+`p6_close`） | 13 | weights freed |
| Stage D：video decoder staged（9.69 GB H2D） | 18,815 | 同 phase 47 |
| Stage D：video decode（t=5,h=4,w=4 → 17 frames） | 19,748 | 同 phase 47 量級（多 frames 但時間相近） |
| Stage D：audio VAE staged | 598 | 605 MB H2D |
| Stage D：audio decode（T=5） | 29 | `decode_comfy` |
| mux（ffmpeg） | 611 | H.264 + AAC mp4 |
| dump | 1 | f32 files + json |
| **wall** | **run 98,519 ms / total 99,499 ms** | plus startup ≈ 99.5 s；run1 109.6 s、ref2va 94.8 s、te_gold 108.7 s |

（`stage_ms` 的 D 為 0 是因為 summary.json 在 `stage_timer(4)` 之前寫入——phase-47 既有行為；CLI 的 `[timings] mux=` 是 `presult.stage_ms[4]` 真正 D 階段 wall（~39–43 s）。）

### 4.4 VRAM 波形（run2 poll，0.3 s；`cli_t2va_run2_vram_poll.txt`）

- peak **25,838 MiB（25.2 GiB）< 28 GiB**；波形與 phase 47 相同：TE stage 高峰（25.7–25.8 GiB）→ 釋放 → DiT open/forward（~20.9 GiB）→ Stage D stage buffer（~9.8 GiB）→ idle 228–415 MiB。TE 與 DiT 不同時駐留（transitions log 的 stage_a finished 在 B1 loaded 之前）。
- Ref2VA 與 te_gold peak 也都是 25,838 MiB。

### 4.5 輸出 / owner-independent

- **CLI** 真正產生（`samples/p48_cli_standalone/results_t2va/`）：`out.mp4`（ffmpeg H.264 64x64 17 frames + AAC 32 kHz stereo 4000 samples）、`video_pixels.f32`（208,896 floats；[1,3,17,64,64] f32）、`audio_pcm.f32`（8,000 floats；[2,4000]）、`summary.json`。**不呼叫 owner ComfyUI/torch runtime**（owner 只用於 p36/37 gold 資料與 tokenizer 檔）；mp4 由 pipeline 的 HostMux（ffmpeg subprocess）產生；`--allow-fallback` 預設 false。
- `results_ref2va/`：同 shape；video maxabs 1.0 rms 0.5223、audio maxabs 0.2973 rms 0.0639（與 T2VA 不同，cond rows 生效）。
- `results_te_gold/`：含 `text_embed.f32`（31×5376）。
- 全部 finite、非全零；video pixels ∈ [0,1] 範圍內（maxabs 1.0 邊界）。
- **owner gold parity（T2VA relL2）**：**未完成，列 Phase 49**。理由/blocker：(a) 需要 owner ComfyUI 端到端 gold（另一 process 載入 30B 級模型 + 取樣；本階段未嘗試——時間/安全考量）；(b) **host tokenizer 是 byte-level**（`xpu_missing::QwenTokenizer`，例如 "hello world"→11、gold prompt→31 tokens），與 owner gold 的 Qwen BPE token ids（[64,8251,11699,389,264,22360,10496]，7 tokens）不一致 → 即使有 TE gold（p36/37 `hidden_f32` [7,5120]）也無法對照（我們的 prompt 走 31 個 byte tokens）。已完成的 component parity 是 cond rows vs validated `p6_layout.py`（7 cases all-equal，§2.1/§3）。

### 4.6 事故 / 停止情況

- **本階段 0 事故**：無 crash / segfault / timeout / engine reset / OOM / Oops / SSH 無反應 / zombie。每次 run 都 gated（前後 dmesg Engine reset、Oops、zombie、owner containers、xpu-smi；外部 timeout 420 s；VRAM poll）；全部 `resets 1→1、Oops 0→0、zombies 0→0、rc=0`。B70 全程開機（uptime 連續 2 days 1:24 → 2 days 1:44，無 reboot）；沒有停/重啟 owner 容器、沒改 owner venv/`~/h3-intel`/系統套件。
- 備註：xpu-smi GPU Memory Used idle 值在 228–415 MiB 間浮動（baseline 本來就如此，phase 47 是 228；本階段 gate 的 pre/post 都只看 resets/Oops/zombies/rc）。

---

## 5. 剩餘 / Phase 49

1. **owner gold parity 完整版**：ComfyUI gold 端到端 T2VA relL2（需要 owner process + 模型載入；先確認時間/資源）。**blocker**：host tokenizer 是 byte-level，需要真的 Qwen BPE tokenizer（owner tokenizer → token ids 對齊），或先把 pipeline 的 tokenization 對齊 owner；p36/37 TE gold（7/16/30 tokens）可用於 TE relL2（但要用 gold token ids 餵 TE，目前 CLI 沒有）。
2. **`snap_frames_17k5` vs pipeline `latent_t = length/4`**：CLI 的 `--frames` 會 snap 到 17k+5（8→22），pipeline 用 `length/4` 當 latent frames（22→5）→ 對 validated `temporal_shape`（17k+5 → latent_t = (n-5)/17*5+2）不一致。相位的 shape 目前只影響測試 shape（plan 不受影響），但語意上應統一（Phase 49）。
3. **`--timeout`（CLI 內部）**：run_with_timeout 的 worker.join 語意會等到 run 完成才回 timeout 錯誤（phase-19 設計），不適合 GPU 硬 timeout；本階段用外部 `timeout`；真要 CLI timeout 需要更細的實作。
4. **Stage C/B2（two_pass）** 仍空；**reuse_kv** 未用；**sparse R2 / attention / fusion** 沒接進 pipeline（Host 佔位）；long context 未做。
5. **video VAE encoder / audio encode / Ref2VA 真實 ref media 路徑**：`--ref-cond-dummy` 只是合成 cond latents；真實 ref image/audio/video → cond latents（preprocess/conditioning 的 ref 路徑）未接；`IAudioVaeEncoder` seam 仍 placeholder。
6. **cond rows 與 audio 語意**：`cond_audio` 現在 per-block T 的 pack（p6_pack_audio），與 phase 47 的單一 T 假設不同；gold parity 對 audio stream 仍未做。
7. **`plan_device_bytes` 的 S/M**：pipeline prepare 仍用 `max_seq_len = length/4`（latent frames）當 DiT plan 的 S；實際 S（=text+cond+audio+video rows）更大 → 實際 peak 25.8 GiB 較 plan 25.2 GiB 高一些但仍 < 28 GiB；應改傳 upper bound（Phase 49）。
8. **TE gold 對照時的 text_embed**：pipeline Stage A 把 TE hidden 5120 relayout 成 5376（zero-pad）；dump 的 text_embed 是 5376 欄（前 5120 是原值）。
9. **`/tmp/xuan-xpu-p48` 保留**（`/tmp/xuan-xpu-p48_logs`、`_out`、`_p6build`、`_patches`、`/tmp/p48tmp` 也保留）；若要清：見 §0 表格的 `rm -rf` 一行。`/tmp/xuan-xpu-p47`、`/tmp/xuan-xpu-p46` 未動。
10. **CMake 的 `XPU_P13BDIT_LIB`** 需要先有 prebuilt libp13bdit.so（p6/p13b device 庫不在 snapshot 裡）；CMake 只連結它 + `xpu_dit_p6_sycl_runtime` TU。若要走完全 in-tree 的 p6/p13b SYCL 建置，仍需 p6build 的 source 進 superbuild（未做）。

---

## 6. 交付物 / repo 佈局

- `XPU_PORT_PHASE48.md`（本檔）
- `xpu/phase48/patches/`：`p48_all_clean.patch`（14 檔、a/ b/ 前綴、對 /tmp/xuan-xpu-p47/snap clean）、`dry_run.log`、每檔 patch（14 個）、`p48_cond_ref_data.hpp`（generated extended cond parity reference）
- `xpu/phase48/work/`：最終 15 檔（xpu-pipeline/{include,src}、xpu-pipeline-integration/{include,src,CMakeLists.txt,tests}、xpu-cli-runner/{CMakeLists.txt,include,src,tests}、xpu-vmm-staging-allocator/CMakeLists.txt）
- `samples/p48_cli_standalone/`：
  - `logs/`（45 檔）：`configure_{host48,real48,sycl48,asan48}.txt`、`build_{host48,real48,sycl48_cli,asan48}.txt`、`ctest_{host48,real48}.txt`、`p43_dit_adapter_test48.txt`、`p43_real_adapters_test48.txt`、`cli_runner_test48.txt`、`te_run_tests48.txt`、`asan48_run.txt`、`md5_p48_files.txt`、`dry_run48.log`、`apply48.log`、`p48_cli_gate.sh`、`cli_preflight_{t2va,ref2va}_{pre,run,post,vram_poll}.txt`、`cli_t2va_run{1,2}_{gate,run,pre,post,vram_poll}.txt`、`cli_ref2va_run1_*`、`cli_te_gold_run1_*`
  - `results_t2va/`：`out.mp4`、`video_pixels.f32`、`audio_pcm.f32`、`summary.json`（md5 見 §0）；`results_t2va_seed42_r1/`、`results_t2va_seed42_r2/`：同上（seeded pattern，bit-identical）
  - `results_ref2va/`：同上
  - `results_te_gold/`：同上 + `text_embed.f32`
  - `tools/`：`gen_cond_ref48.py`、`p48_cli_gate.sh`、`cli_args_t2va.sh`
- B70 `/tmp/xuan-xpu-p48*`（snap + builds + logs + out + patches + p6build）**保留**（見 §0 的 `rm -rf` 清單）。
- **沒有 commit**；沒有動 bot-2；沒有動 phase 1–47 舊檔（只新增 `xpu/phase48/`、`XPU_PORT_PHASE48.md`、`samples/p48_cli_standalone/`）。

---

## 7. 結論 / 下一步

- **refs/FL2VA validated cursor 規則**已實作並對 `p6_layout.py` parity 全等（7 cases：kf0/kf2/refs + kf_audio/refs2/refs3/kf_audio_only；positions maxabs ≤ 3.3e-9、cos/sin ≤ 4.8e-7、mod segments 全等）；cond rows 幾何改成 validated per-block T（cond video T_c、cond audio T_b），讓 validated refs layout 在 CLI 的 `latent_t=5` shape 也能跑。
- **CLI real path** 收尾：queue lifetime bug（dangling `sycl::queue` → runner-owned in-order queue）、spec/config propagation（cond/refs/seed/te_max_seq_len/dump）、dump paths（video/audio/summary/text-embed）、flow flags、`--ref-cond-dummy`（validated refs layout）、`--print-plan`、`--preflight-only`（fail-closed budget gate）；**CMake SYCL path**（`-fsycl` genex、`xpu_dit_p6_sycl_runtime` + `XPU_P13BDIT_LIB`、SYCL TE/vmm targets）、host-stub path 完全不受影響。
- **gated GPU**：新 CLI real path 的 T2VA（twice、bit-identical）、Ref2VA（refs layout、輸出不同）、te_gold prompt 全部 PASS；VRAM peak 25,838 MiB < 28 GiB；stage 分階段 load/free 順序正確（A/B1/D transitions）；resets 1→1、Oops 0→0、zombies 0→0、owner 容器 healthy、無事故；**owner-independent 輸出**（out.mp4 + dump files from CLI，無 owner runtime）。
- **Phase 49 第一件事**：(a) 真 Qwen BPE tokenizer（對齊 owner token ids）→ TE gold relL2 與 owner ComfyUI gold 端到端 T2VA relL2；(b) `snap_frames_17k5` / `temporal_shape` 語意統一（latent_t 計算）；(c) Stage C/B2、reuse_kv、attention/fusion 接入、audio encode / Ref2VA 真實 ref media 路徑；(d) DiT plan 用實際 S 上界；(e) p6/p13b in-tree CMake 建置（若需要）。
