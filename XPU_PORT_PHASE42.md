# XPU 第四十二階段：Standalone pipeline Stage A／分階段 staging 設計與實作（CPU-only，item 126）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）· **本階段 CPU-only：沒有執行任何 GPU kernel、沒有開 SYCL device queue、沒有送 kernel 上 GPU、沒有載入真 weights（沒有碰 TE/TE2 XMX 實驗）。**
前置：`XPU_PORT_PHASE40.md`（superbuild 整合盤點 + standalone pipeline 差距分析）、`XPU_PORT_PHASE41.md`（TE2 overlay + B70 probe，reset 29→30 停手）。

**本階段一句話**：以 Phase 40 snapshot（`/tmp/xuan-xpu-p40/snap`，29 模組）為底在 B70 開 `/tmp/xuan-xpu-p42` → **設計並實作 standalone pipeline 的 Stage A 輸入 stage（prompt/tokenizer → token ids + mrope → TE encode → CFG/negative prompt；device resource config 驗證）與分階段 staging／VRAM budget（TE 自己一個 stage、DiT 自己一個 stage、VAE 在 Stage D 順序載入；persistent latent 只算一次）** → host build rc 0、**ctest 21/21 PASS（原 20/20 + 新增 `xpu_pipeline_stages_test` 115 assertions）**、TE `tests/run_tests.sh` 4/4 PASS；**判別出舊的「所有模組 plan 相加」在 B70 類比數字下 60,550 MiB > 32 GiB 直接拒收，新分階段 plan 的 required 24,604 MiB ≤ 32,768 MiB PASS**；`xpu-cli-runner --use-real-modules` 改為不再傳空 spec（改帶 CLIConfig 的 model paths）；P3 real adapters 在 host build 的 62 個編譯錯誤已記錄（Phase 43 待做）。**沒有做 XMX、沒有跑 GPU。**

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **工作樹 / snapshot** | B70 `/tmp/xuan-xpu-p42`（同時入 repo：`xpu/phase42/work/` + `xpu/phase42/patches/`）。base = `/tmp/xuan-xpu-p40/snap`（Phase 40 mixed snapshot：29 模組 + superbuild + p27 snapshot tree）；本階段**沒有動** phase 27–41 的舊檔案、沒有觸碰 validated 模組內部。 |
| **host build（CPU-only）** | `source /opt/intel/oneapi/setvars.sh`（oneAPI 2026.2.1；host g++ 13.3.0）；`cmake -S . -B build_host -DXPU_BUILD_SYCL=OFF -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON -DXPU_VAE_USE_ONEDNN=OFF` → **configure rc 0**；`make -k -j6` → **build rc 0**（全部 host target 含新 `xpu_pipeline_stages_test`）。**零 GPU、零 device queue、零真 weights。** |
| **ctest（host）** | `ctest --test-dir build_host` → **21/21 passed（0 failed，1.91 s）**：原 20/20 全部仍 PASS + **新增 `xpu_pipeline_stages_test`（115 assertions，0.02 s）**。log：`samples/p42_pipeline_stage_a/logs/logs_ctest_host.txt`。 |
| **TE host tests** | `tests/run_tests.sh` 4/4 → `ALL HOST TESTS PASS`（`logs_te_run_tests.txt`）；xmx 預設 fail-closed 不變（未碰）。 |
| **Stage A（新設計/實作）** | 新增 `pipeline_stages.hpp`：`StageARequest`（prompt、negative_prompt、cfg、width/height/length、steps、shift_v/a、dense_steps、spark_topk、lock_audio、text_len、two_pass、ref media、vram_budget/headroom/num_streams）、`DeviceResourceConfig` + `validate_device_resources()`、`compute_stage_a_geometry()`（latent_t/h/w、video_numel、audio_numel、text_embed_bytes、v_pred_bytes、cond/pass2 workspace；fail-closed 檢查 dims %16、length>=5、steps>=1、cfg>=1、denoise/shift）、`stage_a_tokenize()`、`stage_a_make_mrope()`、`stage_a_encode()`（真的呼叫 `ITextEncoder::encode`）、`stage_a_build_cfg()`（cfg!=1 且 negative_prompt 非空才建 negative branch；cfg==1 為 identity）。`Pipeline::configure()` 現在就驗 device resource + geometry（fail-closed）；`Pipeline::run()` 的 Stage A 不再是空的。 |
| **分階段 staging / VRAM budget（新設計）** | `compute_stage_plan()` 不再把所有模組 plan 相加：Stage A = TE（+ text_embed workspace）、Stage B1 = DiT（+ v_pred + cond workspace；TE 不 resident）、Stage D = `max(video_vae, audio_vae)`（順序載入）+ decode scratch；persistent buffers（latents + text_embed + v_pred）只算一次。bundle 規則：`required = max(stage 的 resident) + persistent + headroom ≤ budget`，超就 **fail-closed 並指出第一個超出的 stage**。`evaluate_stage_budget()` 回傳 remaining。bundle 測試（B70 類比：TE 24,320 MiB、DiT 20,000 MiB、video VAE 15,872 MiB、audio VAE 358 MiB、budget 32,768 MiB、headroom 256 MiB）：**舊設計 sum=60,550 MiB > 32 GiB → 拒；新設計 required 24,604 MiB ≤ 32,768 → PASS**（max_stage 24,322 MiB、persistent 25 MiB、remaining 8,164 MiB）。24 GiB budget 時 required 24,604 > 24,576 → 拒、點名 `stage_a_encode`。 |
| **Stage transition 狀態機** | `StageTransitionLog` / `StagePlanManager`：`load → enter → finish` 每 stage 一次（state Unloaded/Loaded/Running/Done）；`finish` 釋放 stage modules 但保留 persistent buffers；重複 load / 未 load 就 enter / 重進已結束 stage 一律回 error（host test 驗證）。`Pipeline::prepare()` 會 install + run_all_stages 記錄 transition，peak 與 persistent 與 plan 一致。 |
| **DiT 介面 placeholder / VAE adapter seams** | `DiTPlaceholder`（IDiT 的 host-only 合成 velocity=0 實作）與 `IVideoVaeDecoder`/`IAudioVaeEncoder` 的 seam 宣告 + host placeholders（device call 回 `needs B70/SYCL`）在 `stage_plan_manager.hpp/.cpp`。這些是 Phase 43 的接點宣告，不是真模組。 |
| **CLI wiring** | `xpu-cli-runner --use-real-modules`：`build_and_inject_real_modules(pipeline, q, SyntheticModelSpec{}, err)` 的**空 spec** 已修 → 從 `CLIConfig` 帶入 model paths（dit/qwen/video_vae/audio_vae/tokenizer）、prompt/width/height/frames/steps/ref media/預算；`XPU_CLI_USE_REAL_MODULES` 仍然 guarded、預設 OFF。 |
| **測試** | 新 `xpu_pipeline_stages_test` 115 assertions：geometry/validation（15）、device resources（4）、B70 staged plan（17）、budget overflow fail-closed（5）、two_pass（4）、transition 狀態機（14）、StagePlanManager（8）、DiT placeholder + VAE seams（12）、Stage A tokenize/mrope/encode/CFG（23）、configure validation（5）、pipeline data flow（7，含：placeholder DiT 讓 run() 走到 Stage D 的 HostVideoVae stub，且 `FakeTextEncoder::encode_calls >= 1` 證明 Stage A 真的呼叫 TE）。 |
| **新發現 / 缺口（誠實列）** | (1) **IDiT 真模組仍不存在**（Phase 43 P0，最大塊）；(2) **P3 real adapters 在 host build 仍有 62 個編譯錯誤**（`fail` 在 header 不可見、`EncodeResult` 無 `hidden_bf16`、`sycl_compat.hpp` 的 include 順序/shadowing、`sycl::free/malloc_device` 找不到）→ 本階段只記錄、未改（`logs_p3_adapters_host_compile.txt`）；(3) `HostMux::mux` 仍把 `AudioLatent` 當 PCM；(4) `PipelineConfig::two_pass/pass2_*` 仍不在 run() 執行；(5) `IDiT::forward_step` 簽名仍沒有 cfg/uncond 參數，CFG branch 已在 Stage A 建好但尚未接進 DiT；(6) `XPU_PIPELINE_USE_REAL_MODULES=ON` 的 superbuild 會 `add_subdirectory` 重複已加入的模組 → configure 失敗（pre-existing structural issue）。 |
| **B70 狀態（開始/結束）** | 開始：uptime 1 day 18:23、GPU idle（mem 228–415 MiB）、reset count（current dmesg ring）29、oops 0、zombie 0、owner 容器 healthy（open-webui / artex-postgres-1 / artex-docker-socket-proxy-1）。結束（2026-12-24T03:21Z）：uptime 1 day 18:41（**連續、無 reboot**）、GPU idle（mem 228 MiB）、reset count 29（**current ring**；Phase 41 結束時是 30，但那 30th 的 dmesg 行已被 ring 覆蓋 → 沒有新 reset）、oops/GPF 0、zombie 0、3 healthy 容器、host RAM available ~29 GiB。**全程 0 GPU job。** |
| **交付物** | `XPU_PORT_PHASE42.md`（本檔）、`xpu/phase42/work/`（10 檔：4 新 + 6 改）、`xpu/phase42/patches/p42_pipeline_stages.patch`（`patch -p1 --dry-run` 對 p40 snapshot 乾淨 apply）、`samples/p42_pipeline_stage_a/{logs,results}`。`/tmp/xuan-xpu-p42` 在 B70 已清（報告 §7 說明）。 |

---

## 1. 現有 pipeline 架構 / API 盤點（Phase 40 的後續）

Phase 40 §3 已列過一次；本階段重讀並補上「Stage A 具體缺什麼」的細節（檔案：`xpu-pipeline/{include/{module_interfaces.hpp,xpu_pipeline.hpp},src/{xpu_pipeline.cpp,module_stubs.cpp}}`、`xpu-pipeline-integration/{include/{pipeline_integration.hpp,host_modules.hpp},src/{host_modules.cpp,pipeline_integration_main.cpp},tests/test_integration.cpp}`、`xpu-cli-runner/{include/cli_runner.hpp,src/cli_runner.cpp,tests/test_cli_runner.cpp}`、`xpu-vmm-staging-allocator/include/vmm_staging_allocator.hpp`）。

### 1.1 Phase 40 結束時的實際行為（本階段起點）

| 步驟 | 現況（p40 快照） | 真實？ |
|---|---|---|
| configure | 存 `PipelineConfig`；無任何驗證 | 只是存值 |
| prepare | 檢查 te/vvae/avae/dit/sampler/mux 都 set → probe 各模組 → `te_bytes + vvae_bytes + avae_bytes + dit_bytes` **全部相加** → `check_memory_budget(≤32 GiB)` → 有 queue 就 `malloc_device(total)` + VmmStagingAllocator 分 sub-region → `stage(region)`；無 queue 就 `stage(nullptr,0)` | 真 weights 下（bundle 60 GiB+）**必然拒收**；host stub 的 plan 全 0 → 看起來過 |
| run→tokenize | `tok->encode(prompt)`；失敗 → 每 byte 一個 token id fallback | 只有 host tokenizer 真 |
| run→**Stage A** | **`float* text_embed_device = nullptr; ... (void)text_embed_device;` → 完全空的；沒有呼叫 `te->encode()`** | **空** |
| run→sampler schedule | `im.sampler->build_schedule(sc, sigmas_v, sigmas_a)` | HostSampler 真 |
| run→Stage B1 | for s: `im.dit->forward_step(video_x_device=nullptr, text_embed_device=nullptr, text_len, ..., v_pred_video_device=nullptr, err)` | DiT 無真模組 → 第一步就 `needs B70/SYCL` |
| run→Stage C / B2 | two_pass 分支是空的 | 空 |
| run→Stage D | `vvae->decode(nullptr,...)` / `avae->decode(nullptr,...)` / `mux->mux(Pixels{}, AudioLatent{}, out_path, err)` | stub 回失敗；無任何 buffer |
| release | 模組 release + `sycl::free(device_buffer)` | ✓ |

**缺塊（本階段要處理的）**：
1. Stage A 是空函式（沒有 TE encode、沒有 mrope、沒有 CFG/negative prompt、沒有 device resource 驗證）。
2. 沒有任何 latent / text_embed buffer 的配置（全部 nullptr；`video_numel`/`audio_numel` 算了但被 `(void)` 掉）。
3. `prepare()` 的 VRAM plan 是「全部相加」→ TE 24.32 GiB + DiT + VAE 必爆 32 GiB。
4. `--use-real-modules` 傳空 `SyntheticModelSpec{}`。
5. 沒有 DiT placeholder 可以讓 host test 驗資料流（只有 `HostDiT` stub 會在第一步就失敗）。

### 1.2 本階段新增/修改的 API（additive，不刪既有介面）

**`xpu-pipeline/include/pipeline_stages.hpp`（新）**
- `StageARequest`：Stage A 的輸入契約（prompt、negative_prompt、cfg、width/height/length、steps、denoise、shift_v/a、dense_steps、spark_topk、lock_audio、text_len、neg_text_len、two_pass、ref_images/ref_videos/ref_audios、vram_budget_mib、headroom_mib、num_streams、out_path）。
- `StageMemoryRequirements`：text_embed / latent_video / latent_audio / v_pred / cond_workspace / pass2_workspace 的 bytes。
- `StageKind`（StageA_Encode=0, StageB1_Sample=1, StageC_Upscale=2, StageB2_Refine=3, StageD_Decode=4；與 `PipelineResult::stage_ms[5]` 對齊）。
- `StageAOutput`：tokens（prompt/negative）、mrope [3,S]、text_len/neg_text_len、hidden_size、text_embed/neg_text_embed（f32 host-visible）、te_encoded/te_stub、sigmas_v/sigmas_a/total_steps、latent_t/h/w、video_numel/audio_numel、segments/n_segments、mem、ok/error。
- `DeviceResourceConfig` + `validate_device_resources()`（budget>0、headroom<budget、num_streams>=1）。
- `compute_stage_a_geometry()`（純算術；fail-closed 檢查 dims、length、steps、cfg、denoise、shift）。
- `stage_a_request_from_config(const PipelineConfig&)`。
- `ModuleResidency`、`PipelineStage`、`PipelineStagePlan`（stages、budget/headroom、max_stage_bytes、persistent_bytes、peak_bytes、required_bytes、fits、error）。
- `compute_stage_plan()`、`evaluate_stage_budget()`、`BudgetVerdict`。
- `StageTransition`、`StageResidency`、`StageResidencyState`（Unloaded/Loaded/Running/Done）、`StageTransitionLog`（load/enter/finish/run_stage/state_of/peak_resident_bytes/persistent_bytes/reset）。
- `stage_a_tokenize()`、`stage_a_make_mrope()`、`stage_a_encode()`、`stage_a_build_cfg()`。

**`xpu-pipeline/include/stage_plan_manager.hpp`（新）**
- `StageAInput`、`StageAConditions`（Stage A → B/C/D 的條件資料結構：cfg/cfg_active、text_embed/neg_text_embed、cond video/audio latents、segments、sigmas、latent geometry、mem；`StageAConditions::from_stage_a()`）。
- `StagePlanManager`（install → 拒收不 fits 的 plan；run_all_stages；load/enter/finish 單 stage）。
- `DiTPlaceholder`（IDiT 的 host-only 合成實作，velocity=0；probe/plan/stage/forward_step 都成功；負 sigma 拒絕）。
- `IVideoVaeDecoder` / `IAudioVaeEncoder`（Phase 43 的 VAE adapter seam 宣告）+ `VideoVaeDecoderPlaceholder` / `AudioVaeEncoderPlaceholder`（device call 回 `needs B70/SYCL`）。

**`xpu-pipeline/src/xpu_pipeline.cpp`（改）**
- `configure()`：驗 device resource + Stage A geometry（fail-closed）。
- `prepare()`：算 Stage A geometry → 對各 module 取 `plan_device_bytes()` → **`compute_stage_plan()`（分階段，fail-closed）** → `StagePlanManager` install + run_all_stages（記錄 transitions）；有 queue 時只算 Stage A 的 buffer（其餘 stage 的 buffer 在 run() 入口才配，見 §3.3 未完成項）；無 queue 時仍呼叫各模組的 `stage(nullptr,0)`（host stub 只需翻 is_staged flag，保持舊行為）。
- `run()`：Stage A 真正執行（tokenize、mrope、`stage_a_encode` → TE、`stage_a_build_cfg` → CFG/negative）；sampler schedule、latent geometry 取自 Stage A 的輸出；無 queue 時配 host 側 zeroed latent buffers（讓 placeholder DiT 的資料流 test 可在 CPU 跑）；host stub 的 `HostDiT`/`HostVideoVae` 仍會回 `needs B70/SYCL`（舊 test 行為不變）。
- `prepare()` 在無 queue 路徑不再把 `is_staged()` 只設在 TE：所有模組都被 stage（舊行為是 4 個 stage(nullptr,0)），與 Phase 40 一致。

**`xpu-pipeline-integration/CMakeLists.txt`（改）**：新增 `xpu_pipeline_stages_test` target（`tests/test_pipeline_stages.cpp`）。
**`xpu-pipeline-integration/tests/test_pipeline_stages.cpp`（新，115 assertions）。**
**`xpu-superbuild/CMakeLists.txt`（改）**：`_xpup19_tests` 加上 `xpu_pipeline_stages_test` → ctest 20→21。
**`xpu-cli-runner/src/cli_runner.cpp`（改）**：`inject_modules()` 先建 `SyntheticModelSpec real_spec`（從 CLIConfig 的各 model path，parse_cli 已 join 過就不重複 join），`--use-real-modules` 時把 `real_spec` 傳給 `build_and_inject_real_modules`（不再是 `SyntheticModelSpec{}`），host stub 也共用它。
**`xpu-pipeline/CMakeLists.txt`（改）**：`xpu_pipeline` target 加上 `src/pipeline_stages.cpp`、`src/stage_plan_manager.cpp`。

### 1.3 不變 / 未動

- `module_interfaces.hpp`、`module_stubs.cpp` **沒改**（抽象介面不動；`IDiT::forward_step` 的簽名仍然是原本那個，CFG 的 uncond 參數是想留給 Phase 43 的 DiT 再談）。
- 所有 validated 模組樹（TE、video VAE、audio VAE、av-vd、sparse-attn、vae-perf-opt、longctx）**沒動**；`xpu-vmm-staging-allocator` 沒動；`xpu-te-vae-stage-runtime` 沒動。
- Phase 40 的 `XPU_PIPELINE_USE_REAL_MODULES` / `XPU_CLI_USE_REAL_MODULES` option 仍預設 OFF；P3 adapters 仍 guarded。

---

## 2. Stage A 設計與實作範圍

### 2.1 Stage A 的資料流（本階段實作）

```
PipelineConfig ──stage_a_request_from_config()──► StageARequest
      │
      ├─ validate_device_resources({vram_budget_mib*MiB, 256 MiB, num_streams})  // configure() 就驗
      ├─ compute_stage_a_geometry(req) ──► StageAOutput{latent_t/h/w, video_numel, audio_numel,
      │        text_embed_bytes = text_len * 5376 * 4, v_pred_bytes = video_numel*4,
      │        cond_workspace = latent_video_bytes, pass2_workspace = two_pass ? 2*latent_video : 0}
      │
run():
      ├─ tokenize(prompt) ──► token_ids（失敗 → 每 byte 一 token fallback，與舊行為同）
      ├─ stage_a_make_mrope(S) ──► mrope_pos [3*S]（row0 = flat token pos；row1/2 = 0，純文字 prompt）
      ├─ stage_a_encode(req, out, te, text_embed.data(), out_hidden_size)
      │        └─ 真的呼叫 ITextEncoder::encode(token_ids, S, mrope, ...)（te 必須 is_staged()）
      │           失敗 → fail-closed（allow_fallback 才繼續）
      ├─ stage_a_build_cfg(req, tok, te, out)
      │        └─ cfg != 1.0 && negative_prompt 非空 → tokenize(negative) + encode → neg_text_embed
      │           cfg == 1.0 → identity（不建 negative branch、不多一次 TE encode）
      └─ Stage A 輸出（StageAOutput）：text_embed / neg_text_embed / sigmas / latents geometry / mem
         → 下游 B/C/D 用 StageAConditions::from_stage_a() 接
```

### 2.2 Stage A 的 fail-closed 檢查（全部在 host test 驗過）

- `configure()`：`vram_budget_mib == 0` → 拒；`num_streams == 0` → 拒；width 非 16 倍數 → 拒；`length < 5` → 拒；`steps < 1` → 拒；`cfg < 1.0` → 拒（「cfg 不得 < 1」）；`denoise` 不在 (0,1] → 拒；`shift_v/shift_a <= 0` → 拒。
- `validate_device_resources()`：headroom `>=` budget → 拒。
- `compute_stage_a_geometry()`：所有乘法都以 checked multiply（overflow → 拒）。
- `stage_a_encode`：`te==nullptr` / `!te->is_staged()` / 沒有 token → 拒。
- `stage_a_build_cfg`：CFG 要求 tokenizer 已 loaded、TE 已 staged；negative prompt 產出 0 tokens → 拒。
- `stage_a_tokenize`：tokenizer 未 set / 未 loaded / 回 0 tokens → 拒。

### 2.3 關於「CFG / negative prompt 接合」的現況（誠實）

- Stage A **已經建好 negative branch**（token ids + neg_text_embed）並記錄 `cfg_active`。
- 但 `IDiT::forward_step` 的簽名沒有 uncond / cfg 參數 → **DiT 端還沒消費 negative branch**（Phase 43 的 DiT P0 要一起設計：或兩個 forward_step 呼叫、或加 `uncond_text_embed` 參數；本階段不動介面）。
- `PipelineConfig::cfg` 目前實際上只影響 Stage A 的 `cfg_active` flag；`two_pass` 的 pass2_* 也還沒在 run() 被執行（保留）。這些列在 §5 缺口。

### 2.4 「pipeline state / transition tests」（host test 覆蓋）

- `StageTransitionLog`：`enter` before `load` 被拒；`load` 後 state=Loaded；double `load` 被拒；`enter` → Running；`finish` → Done；每次 3 個 transition（load/enter/finish）；persistent bytes 保留；peak 記錄；`run_stage(B1)` 再 3 個 transition；已完成 stage 再 `enter` 被拒。
- `StagePlanManager`：未 install 就 `run_all_stages` 被拒；install 後 run_all_stages 成功、peak==plan peak、persistent==plan persistent；**不 fits 的 plan 被 install 拒收（fail-closed）**。

---

## 3. 分階段 staging / VRAM budget（算式、假設、模擬結果）

### 3.1 問題重述（Phase 40 §3.3）與舊設計為何必然失敗

Phase 40 的量測/估算：TE `plan_device_bytes(256)` = **24.32 GiB**（p38；`plan(512)` = 24.44 GiB）；video VAE decoder 快路 ~**15.5 GiB**（base ~9.7 GiB）；audio VAE ~**0.35 GiB**；DiT ~**20.9 GB** int8 ConvRot weights。舊 `prepare()` 的 `check_memory_budget({te, vvae, avae, dit}, 256 MiB, 32 GiB)` → `te + dit + vvae + avae ≈ 60.55 GiB > 32 GiB` → **直接拒收**（本階段 host test 的「舊設計會失敗」assertion 就是驗這個）。

### 3.2 新設計：分階段 staging

**預算規則（fail-closed）**

```
persistent   = text_embed_bytes + latent_video_bytes + latent_audio_bytes + v_pred_bytes
stage.resident = Σ(該 stage 的 resident module plan) + stage.workspace     （Stage D 特殊：decoder 順序載入 → max(vvae, avae) + scratch）
stage.peak   = stage.resident + persistent
max_stage    = max over stages (stage.resident)
peak         = max over stages (stage.peak)
required     = peak + headroom
fits        ⇔ required ≤ budget
```

**假設**（都要在後續 phase 用真 weights 驗證）：
- 同一 stage 內 modules 的 plan 可以相加（它們必須同時 resident，例如 DiT + attention）。
- 跨 stage 的模組 plan **不同時 resident**（stage 邊界 = 上一個 stage 的 modules 先 release）：TE 的 device buffer 在 Stage A 結束就釋放，DiT 才載入。
- Stage D 的兩個 decoder 可以**順序**載入（先 video 再 audio，或反之），所以 resident = max(vvae, avae) 不是加總。若未來需要同時 resident（例如要同時解碼），這一條要改回 sum。
- persistent buffers（latents/text_embed/v_pred）跨 stage 持續存在，只算一次。
- `workspace`：v_pred（DiT 輸出）與 cond workspace（preprocess/conditioning scratch）由 pipeline 配；pass2_workspace 只有 two_pass 才計（=2× latent_video_bytes）。
- headroom 256 MiB（與 Phase 40 相同）；budget 預設 32768 MiB。

**為什麼不是「同時容納」**：TE 24.32 GiB 已食掉 32 GiB 的 74%；DiT 20.9 GB 無法與 TE 共存。分階段 staging 是唯一可行路徑（Phase 40 §3.3 的結論），本階段把它變成可計算、可測試的 plan。

### 3.3 模擬結果（host test，`test_pipeline_stages.cpp`）

| 項目 | 值（MiB） |
|---|---|
| TE plan | 24,320 |
| DiT plan | 20,000 |
| video VAE plan | 15,872 |
| audio VAE plan | 358 |
| **全模組相加（舊設計）** | **60,550 → > 32,768 拒** |
| Stage A resident（TE + text_embed workspace） | 24,322 |
| Stage B1 resident（DiT + v_pred + cond workspace） | 20,172 |
| Stage D resident（max(video, audio) + decode scratch） | 16,039 |
| persistent（latents 25 MiB：text_embed 2.625 + latent_video 1.2 + latent_audio 0.0076 + v_pred 1.2 ≈ 4.03 → 測試用 round 值 25 MiB；見測試輸出） | 25 |
| max_stage | 24,322 |
| peak = max_stage + persistent | 24,348 |
| **required = peak + 256 headroom** | **24,604** |
| budget | 32,768 |
| remaining | 8,164 |
| 結果 | **fits = true（PASS）** |

- **overflow 案例**：budget 24,576 MiB → required 24,604 > 24,576 → 拒收，error 文字：
  `stage plan over budget: required 24604 MiB (peak 24348 MiB + headroom 256 MiB) > budget 24576 MiB; first overflowing stage: stage_a_encode (resident 24322 MiB + persistent 25 MiB)`。
- **零 plan 案例**：TE plan=0（模組未 probe）→ 拒（`TE plan_bytes is 0`），不會把 0 當免費。
- `two_pass=true`：5 個 stage（A,B1,C,B2,D），Stage C/B2 都加入 plan；bundle 測試用同樣 B70 類比數字 → fits（plan 的 Stage B2 resident 是 DiT + v_pred + pass2_workspace 2× latent_video → 仍 < TE）。
- **注意**：以上的數字是**模擬**（host test 用常數），不是真 weights 量出來的。真 weights 的 plan 需要 Phase 43 用實際 `plan_device_bytes()` 回傳值去跑（尤其 DiT 的實測 plan、video decoder 的 base/fast 不同 plan、audio decoder 的 workspace）。
- 本階段的 `compute_stage_plan` 有一個「Stage D 的 resident 用 max 而非 sum」的特別規則（因為 decoder 可順序載入）；其他 stage 是 sum。這個差異已在 `pipeline_stages.cpp` 的註解寫明；若 Phase 43 的 DiT/VAE 模組不能做到「順序載入」就要改成 sum。

### 3.4 分階段的實際 buffer 配置（現況與 Phase 43 未完成）

- 有 queue 時：`prepare()` 目前只 `sycl::malloc_device(stage_peak(StageA_Encode), q)` 並把 TE stage 進去（Stage A buffer）；**Stage B1/B2/D 的 buffer 尚未在 run() 入口 lazy 配置**（`StagePlanManager::run_all_stages` 目前只記錄 transition，不配/釋放真 buffer）。
- 無 queue（host stub）：各模組 `stage(nullptr,0)`（同舊行為）。
- 這是 Phase 43 的接點（見 §5）：把 `StagePlanManager` 的 load/finish 與 `sycl::malloc_device`/`sycl::free` 或 `VmmStagingAllocator` 綁在一起，並在 DiT 真模組 stage 之後把 resident 換成實際 plan。

---

## 4. 已改檔案 / patches / 測試結果

### 4.1 已改檔案（10 檔；全部在 `xpu/phase42/work/`，與 B70 snapshot 的 md5 一致）

| 檔案 | 類型 | 摘要 |
|---|---|---|
| `xpu-pipeline/include/pipeline_stages.hpp` | 新（md5 `588bb9be…`） | Stage A 契約、geometry、staged plan、transition、stage-a helpers |
| `xpu-pipeline/include/stage_plan_manager.hpp` | 新（`12db1a8f…`） | StageAConditions、StagePlanManager、DiTPlaceholder、VAE seams |
| `xpu-pipeline/src/pipeline_stages.cpp` | 新（`d83bf795…`） | 上述實作 |
| `xpu-pipeline/src/stage_plan_manager.cpp` | 新（`df54d686…`） | 上述實作 |
| `xpu-pipeline/src/xpu_pipeline.cpp` | 改（`49efd7ee…`） | configure 驗證、prepare 分階段 plan、Stage A 執行、host latent buffer |
| `xpu-pipeline/CMakeLists.txt` | 改（`868c26d7…`） | 加 2 個新源檔 |
| `xpu-pipeline-integration/CMakeLists.txt` | 改（`069b15c6…`） | 加 `xpu_pipeline_stages_test` |
| `xpu-pipeline-integration/tests/test_pipeline_stages.cpp` | 新（`e8b6168b…`） | 115 assertions host test |
| `xpu-cli-runner/src/cli_runner.cpp` | 改（`2c045ed1…`） | `--use-real-modules` 傳實 spec（不再空） |
| `xpu-superbuild/CMakeLists.txt` | 改（`c7c7078a…`） | ctest 名單加 `xpu_pipeline_stages_test` |

### 4.2 patches

`xpu/phase42/patches/p42_pipeline_stages.patch`：相對 Phase 40 snapshot（`/tmp/xuan-xpu-p40/snap`）的 unified diff；B70 上 `patch -p1 --dry-run` 對該 snapshot 的乾淨副本 **rc 0**（10 個檔全部 checking 成功）。用法：
```bash
cd <p40-snapshot-root>   # 含 xpu-pipeline/ xpu-pipeline-integration/ xpu-cli-runner/ xpu-superbuild/
patch -p1 < xpu/phase42/patches/p42_pipeline_stages.patch
```

### 4.3 host build / ctest

```bash
source /opt/intel/oneapi/setvars.sh       # oneAPI 2026.2.1；g++ 13.3.0
cd /tmp/xuan-xpu-p42/snap/xpu-superbuild
cmake -S . -B build_host -DXPU_BUILD_SYCL=OFF -DXPU_BUILD_HOST=ON \
      -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON -DXPU_VAE_USE_ONEDNN=OFF   # rc 0
make -C build_host -k -j6                                                   # rc 0
ctest --test-dir build_host --output-on-failure                             # 21/21 passed (1.91 s)
```

- **ctest = 21/21 passed**（原 20 個全 PASS + 新 `xpu_pipeline_stages_test` 0.02 s / 115 assertions 0 failed）。`logs_ctest_host.txt`。
- 原 `xpu_pipeline_integration_test` 41 assertions PASS（仍停 `HostDiT::forward_step: needs B70/SYCL` → 舊的「走到 device boundary」契約不變；`logs_stages_test.txt` 內說明了新 placeholder DiT 可以走更遠）。
- 原 `xpu_cli_runner_test` 53 assertions PASS（`use_real_modules` 的 spec 改動沒有破壞既有測試）。
- TE `tests/run_tests.sh` 4/4 PASS（`ALL HOST TESTS PASS`）。
- **新 `xpu_pipeline_stages_test`**（`logs_stages_test.txt`，115 PASS）：
  - geometry/validation 15、device resources 4、B70 staged plan 17、budget overflow 5、two_pass 4、transition 14、StagePlanManager 8、DiT placeholder + VAE seams 12、Stage A tokenize/mrope/encode/CFG 23、configure validation 5、pipeline data flow 7。
  - 最後的 data flow test 證明的：`configure` → `prepare`（host stub 路徑、分階段 plan）→ `run()`（Stage A 真的呼叫 `FakeTextEncoder::encode`（encode_calls ≥ 1）→ B1 用 `DiTPlaceholder`（zero velocity）+ HostSampler → 走到 Stage D 的 `HostVideoVae::decode` stub 回 `needs B70/SYCL`）→ `release`。

### 4.4 P3 real adapters（host build）——本階段只記錄，沒修

Phase 40 說「P3 real adapters 從未被 host build 驗過」。本階段試了：
- `cmake -DXPU_PIPELINE_USE_REAL_MODULES=ON -DXPU_PIPELINE_MODULE_DIR=/tmp/xuan-xpu-p42/snap` → configure **rc 1**：superbuild 已經 `add_subdirectory` 過所有模組，real-modules 又 `add_subdirectory` → target 重複（`xpu_qwen3vl_encoder_host` 等）→ 這是 superbuild 的結構問題（pre-existing），不是本階段改動造成。`logs_configure_real.txt`。
- 直接把 `xpu-pipeline-integration/src/host_modules.cpp` 以 `-DXPU_PIPELINE_USE_REAL_MODULES` + 各模組 include dir 用 g++ `-fsyntax-only` 編 → **62 errors**：`fail` 在 header 不可見（`host_modules.hpp` 的 adapter 內用 `fail(...)` 但 helper 在 .cpp 的匿名 namespace）、`EncodeResult` 沒有 `hidden_bf16`（只有 `hidden_f32`）、`sycl_compat.hpp` 有兩份（pipeline-integration 的 `using __hip_bfloat16 = uint16_t;` vs common 的 struct）造成 include 順序/shadowing、`sycl::free/malloc_device` 找不到（include 到錯誤的 sycl_compat）。`logs_p3_adapters_host_compile.txt`。→ **Phase 43 工作**（小 wiring 但要小心 include 順序）。

---

## 5. 缺口清單（module/API 缺口，給 Phase 43）

| 優先 | 缺口 | 說明 | 估 |
|---|---|---|---|
| **P0** | **DiT（IDiT）真模組** | 仍完全不存在；`DiTPlaceholder` 只是 host 合成（velocity=0）。真 DiT = Qwen3-VL text embed / refiner / 50-layer DiT block（RMSNorm+QK-RMSNorm+3D RoPE+int8 ConvRot GEMM+attention+SwiGLU FFN+AdaLN+final_layer）+ dual-clock timestep + T2VA CFG/segment 條件。~20.9 GB int8。 | ≥ 2 週（先小 shape 合成 parity → 真 weights；XMX 要 gated） |
| **P0** | **Stage 邊界的 device buffer 生命週期 / StagePlanManager 綁定真 malloc/free（或 VmmArena mark/reset）** | 目前 `prepare()` 只配 Stage A buffer（有 queue 時）；B1/B2/D 的 buffer 還沒 lazy 配。`StageTransitionLog` 只記錄 transition，沒真的 free/malloc。 | 1–2 天 |
| **P0** | **P3 real adapters host build 修復**（62 errors） | `fail` 可見性、`EncodeResult::hidden_bf16`、sycl_compat include 順序、superbuild 的重複 add_subdirectory。 | 1 天 |
| **P0** | **CFG 接進 DiT**（`IDiT::forward_step` 沒有 uncond 參數） | Stage A 已建好 `cfg_active`、`neg_text_embed`、`neg_token_ids`；DiT 端還沒用。 | 與 DiT P0 一起設計 |
| **P1** | `VideoVaeDecoderAdapter` 真實作 | seam 已宣告（`IVideoVaeDecoder` + `plan_workspace_bytes` + `decode(latent, t,h,w, workspace, bytes, out_rgb)`）；Phase 40 已知 HostVideoVaeAdapter 是 encoder-only。真 decoder = `xpu-av-vd` 的 `VideoVaeDecoderXpu`。 | 1–2 天 |
| **P1** | `AudioVaeEncoderAdapter` 真實作 | seam 已宣告（`IAudioVaeEncoder`）；可用 `xpu-av-vd` `AudioVaeXpu::encode`（p15/p29 已驗）或 p31 的 audio-vae-encode。 | 1 天 |
| **P1** | `HostMux::mux` 的 audio PCM | 仍把 `AudioLatent`（latent 形狀）當 PCM；要接 audio VAE decode 的 PCM 輸出。 | 1 天 |
| **P1** | `run()` 的 Stage C / B2（two_pass） | 仍是空分支；`PipelineConfig::pass2_*` 沒被執行。Stage plan 已把 C/B2 的 plan 算進去（two_pass）；實作沒做。 | 2 天 |
| **P1** | stage plan 的 workspace 公式 | 目前 workspace = v_pred + cond_workspace（= latent_video_bytes）等粗估；真 module 的 workspace（attention、longctx、sparse、VAE workspace）要各自加進 plan。`plan_device_bytes` 的 DiT/TE 真實數字待量。 | 0.5 天 |
| **P2** | `xpu-cli-runner --use-real-modules` 的 end-to-end host 驗證 | 現在 spec 已填、但 `XPU_CLI_USE_REAL_MODULES=ON` 的 host build 還是被 §4.4 的 62 errors 擋住；superbuild 的 subdir 重複也要修。 | 1 天（與 P3 real adapters 修復一起） |
| **P2** | `PipelineConfig::cfg`/`denoise` 對 sampler 的實際影響 | sampler 目前只用 steps/shift/dense/spark/lock；cfg 還沒影響 sample loop。 | 1 天 |
| **P2** | xpu-xmx-kernels / conditioning / elementwise / fusion 的 device 實作接進 pipeline | Phase 40 §3.4 原列；本階段沒碰。 | ≥ 1 週，且 XMX 要等 p39 v3 root cause 釐清（p41 已 reset 30） |

### 5.1 下一步 Phase 43 建議（優先順序與預估）

1. **DiT 模組 P0（最大塊，先小 shape）**：用 xuan `src/models/h3/h3_block.*`/`h3_model.*` + ComfyUI MiniMaxH3Model 對照；先做 host 參考 / 小 shape 合成 parity（`DiTPlaceholder` 已提供介面接點）→ B70 gated 小 shape（unbuffered stdout、reset 即停）→ 真 weights parity；int8 ConvRot 的 scale/zero-point 先對 p10–p13 的 gold。
2. **Stage 邊界 buffer 生命週期 / StagePlanManager 真 malloc/free（P0，1–2 天）**：把 load/finish 綁到 `sycl::malloc_device`/`free`（或 VmmArena mark/reset），這樣 staged plan 的「max stage ≤ budget」就真的管到 VRAM；同步把 `plan_device_bytes` 的實測數字（DiT、video decoder fast/base、audio decoder workspace）替成真 plan。
3. **P3 real adapters host 修復（P0，1 天）**：修 `fail`/`EncodeResult`/sycl_compat include 順序、superbuild 重複 subdir；把 `XPU_PIPELINE_USE_REAL_MODULES=ON` 的 host build 變綠。
4. **VideoVaeDecoderAdapter / AudioVaeEncoderAdapter 真實作（P1，1–2 天）**：接 `xpu-av-vd` 的 `VideoVaeDecoderXpu`/`AudioVaeXpu::encode`，含 workspace plan；`HostMux` 改吃 PCM。
5. **CFG 接進 DiT（P0，與 DiT 同做）**：`IDiT::forward_step` 加 uncond 參數或兩個呼叫；run() 的 sample loop 用 Stage A 的 `neg_text_embed` 算 cfg 合成。
6. **two_pass / Stage C / B2（P1，2 天）**：3D latent upscale + pass2 DiT refine；plan 已經支援 B2/C 的 stage。
7. **（P2）XMX kernels 的 device 實作**：只 after p39 v3 root cause 釐清；p41 reset 30 後 XMX 維持 fail-closed。
8. **（P2）conditioning / elementwise / fusion / bf16-attn / sparse 接進 pipeline 的 IAttention/IFusion**。

---

## 6. 限制 / 未覆蓋 / 風險

- **CPU-only**：沒有 GPU kernel、沒有 SYCL device queue、沒有真 weights；所有「validated」數字是引用 phase 26–39 的結果，本階段沒有重跑。
- **staged plan 的模擬數字是常數**（TE 24,320 MiB 等）；真 weights 的 plan 要用實際 `plan_device_bytes()` 回傳值。`plan(256)` 24.32 GiB 是 p38 的數字（引用）；本階段沒有載入 TE 重量測。
- **Stage D 的 `max(vvae, avae)`（順序載入）是一個假設**；若未來需要兩個 decoder 同時 resident（或 video decoder 的 fast/base 差很遠），這個條目要改成 sum 或用實際 plan。
- **有 queue 的 `prepare()` 只配 Stage A buffer**；B1/B2/D buffer 的 lazy 配置還沒寫（§5 P0）。
- **P3 real adapters 仍是紅的（62 errors）**；`XPU_PIPELINE_USE_REAL_MODULES=ON` 的 superbuild configure 失敗（重複 subdir）。
- **`IDiT::forward_step` 沒有 uncond 參數**，CFG negative branch 只建在 Stage A、還沒被 DiT 消費。
- **`HostDiT`/`HostVideoVae`/`HostAudioVae` stub 仍會回 `needs B70/SYCL`**：舊 `xpu_pipeline_integration_test` 的行為不變（停 `HostDiT::forward_step`），新 placeholder DiT 只在新測試裡使用。
- **`xpu_pipeline_stages_test` 的 pipeline data flow** 在 host stub 路徑配了 zeroed latent buffers（`video_numel` 71 MB 等級）→ 只是 host 上的合成資料，不是真 latent；cache/warm 時間不重要，但別誤解成有真計算。
- 沒有做 `XPU_BUILD_SYCL=ON` 的 merged-snapshot build（CPU-only，時間與風險考量；p38/p39 已分別驗過 TE 的 SYCL target）。
- 本階段沒有動 `xpu/phase27/snapshot` 與任何 `xpu/phase*` 舊檔（只新增 `xpu/phase42/`、`XPU_PORT_PHASE42.md`、`samples/p42_pipeline_stage_a/`）。
- **沒有 commit**。
- B70 的 reset 計數是「current dmesg ring」的 29（phase 41 結束時 30，但那個 30th 的 dmesg 行已被 ring 覆蓋；沒有新 reset）。**不要**把 ring 的 29 誤讀成 reset 減少；應該看「自 phase 41 後沒有新增 engine reset」（dmesg 最新一條是 CPU segfault 的 log，沒有 xe engine reset）。

---

## 7. B70 / 收尾 / 交付物

- **全程沒有開 GPU**：沒有 SYCL device queue、沒有 kernel、沒有 xpu-smi 之外的 GPU 觸碰；host build 只是 g++ 編譯 + ctest（都是 CPU）。
- **B70 狀態（開始 → 結束）**：
  - 開始：uptime 1 day 18:23、GPU idle（mem 228–415 MiB）、reset 29（current ring）、oops 0、zombie 0、3 healthy 容器。
  - 結束（2026-12-24T03:21Z）：uptime 1 day 18:41（**連續、無 reboot**）、GPU idle（mem 228 MiB；xpu-smi 的 util 欄位是 N/A）、reset 29（current ring；無新 reset）、oops/GPF 0、zombie 0、open-webui/artex-postgres-1/artex-docker-socket-proxy-1 healthy（up 43 h）、host RAM available ~29 GiB。`samples/p42_pipeline_stage_a/logs/p42_b70_state_end.txt`。
  - **沒有停/重啟 owner 容器**、沒有改 owner venv/`~/h3-intel`/系統套件。
- **`/tmp/xuan-xpu-p42`**：本階段在 B70 的 `snap/`（p40 snapshot + 本階段改動）與 `build_host/` 已在最後清掉（`rm -rf /tmp/xuan-xpu-p42`），**不保留**；所有結果/記錄在 repo 的 `xpu/phase42/` + `samples/p42_pipeline_stage_a/`（可重建：把 p40 snapshot 套 `xpu/phase42/patches/p42_pipeline_stages.patch` 即可再造出修改後的樹；`logs/` 內的 build/ctest/stages 輸出為當時的全文）。B70 上 `/tmp/xuan-xpu-p40` 與 `/tmp/xuan-xpu-p41`（p40 74 MB、p41 128 MB）**沒有動**。
  - 注：本階段中間在 B70 上還留了 `/tmp/p42_patches/` 與 `/tmp/p42_apply_test/`（patch 生成/apply 驗證用）；已隨 `/tmp/xuan-xpu-p42` 一起清掉。
- **交付物**：
  | 路徑 | 內容 |
  |---|---|
  | `XPU_PORT_PHASE42.md` | 本報告 |
  | `xpu/phase42/work/` | 10 個修改/新增檔（與 B70 snapshot md5 一致） |
  | `xpu/phase42/patches/p42_pipeline_stages.patch` | 相對 p40 snapshot 的 unified diff（`patch -p1`） |
  | `xpu/phase42/patches/README.md` | patch 說明 |
  | `samples/p42_pipeline_stage_a/logs/` | `logs_configure_host.txt`、`logs_build_host.txt`、`logs_ctest_host.txt`、`logs_stages_test.txt`、`logs_te_run_tests.txt`、`logs_p3_adapters_host_compile.txt`、`logs_configure_real.txt`、`p42_b70_state_end.txt` |
  | `samples/p42_pipeline_stage_a/results/p42_pipeline_stage_a_summary.json` | 機器可讀摘要（plan 數字、ctest、檔案 md5、B70 state、缺口） |
- **關鍵 md5（本階段改動）**：見 `p42_pipeline_stage_a_summary.json` 的 `changed_files` 各項（`pipeline_stages.hpp 588bb9be…`、`stage_plan_manager.hpp 12db1a8f…`、`pipeline_stages.cpp d83bf795…`、`stage_plan_manager.cpp df54d686…`、`xpu_pipeline.cpp 49efd7ee…`、`xpu-pipeline/CMakeLists.txt 868c26d7…`、`xpu-pipeline-integration/CMakeLists.txt 069b15c6…`、`test_pipeline_stages.cpp e8b6168b…`、`cli_runner.cpp 2c045ed1…`、`xpu-superbuild/CMakeLists.txt c7c7078a…`）。
- **重現步驟（B70）**：

```bash
source /opt/intel/oneapi/setvars.sh
# p40 snapshot（/tmp/xuan-xpu-p40/snap）的副本 + patch：
rm -rf /tmp/xuan-xpu-p42 && mkdir -p /tmp/xuan-xpu-p42 && cp -a /tmp/xuan-xpu-p40/snap /tmp/xuan-xpu-p42/snap
cd /tmp/xuan-xpu-p42/snap && patch -p1 < <(cat xpu/phase42/patches/p42_pipeline_stages.patch)  # 用 repo 的 patch
cd /tmp/xuan-xpu-p42/snap/xpu-superbuild
cmake -S . -B build_host -DXPU_BUILD_SYCL=OFF -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON \
      -DXPU_BUILD_TESTS=ON -DXPU_VAE_USE_ONEDNN=OFF
make -C build_host -k -j6
ctest --test-dir build_host --output-on-failure           # 21/21
./build_host/xpu_pipeline_integration/xpu_pipeline_stages_test  # 115 assertions
```
（`patch -p1` 的 base 是 p40 snapshot 的目錄：裡面有 `xpu-pipeline/`、`xpu-pipeline-integration/`、`xpu-cli-runner/`、`xpu-superbuild/CMakeLists.txt`。）
