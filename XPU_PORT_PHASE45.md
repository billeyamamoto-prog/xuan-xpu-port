# XPU 第四十五階段：P6DiTBackend device 實作與 standalone pipeline 接線（CPU-only，item 129）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_PHASE44.md`（TE3/p41fix overlay、B70 gated probe 13/13、xmxbf16 真 weights S=7/16/30 relL2 5.914e-4/5.799e-4/6.307e-4）、`XPU_PORT_PHASE43.md`（IDiTBackend seam、`RealDiTAdapter`、`CpuReferenceDiTBackend`、`P6DiTBackend` 宣告、`StageBufferAllocator`、`AudioLatent::pcm`、HostMux PCM）。

**本階段一句話**：以 Phase 44 snapshot 為底在 B70 `/tmp/xuan-xpu-p45`（**沒有動 bot-2、沒有 commit**）把 Phase 43 只宣告的 `P6DiTBackend` 做成**真正的裝置 backend 實作 seam**——透過一個無 SYCL 型別的 `P6DiTRuntime` vtable 接到既有 validated `xpu/phase6/p6_dit.cpp`（`p6_open/p6_reset/p6_upload/p6_embed_batch/p6_text_rope/p6_forward/p6_close`）與 `xpu/phase13/p13b_dit.cpp`（`p13b_open/p13b_forward_fp/p13b_close`），映射（patchify `(1,2,2)`、channel-major audio pack、f32→bf16 RNE、segment mod_row = t_row*3 + tag、negate 的 velocity）全部 host 可測；另外新增真正可編的 SYCL runtime TU `xpu/phase45/sycl_src/dit_p6_sycl_runtime.cpp`（icpx -fsycl 編譯 rc 0，**沒有執行**）。pipeline gaps：audio velocity/CFG out pointer（`IDiT::forward_step_cfg_audio` + `configure_audio_geometry` + `audio_velocity_supported`，含 `lock_audio` 契約與 P6 audio out 的 negate/unpack）、Stage D PCM 填充（`AudioLatent::pcm` + `pcm_channels=2` + `pcm_samples=latent_t*800`，有 host test）、`SyclStageBufferAllocator` 真 queue path bind、`Pipeline::set_stage_buffer_allocator`。全程 **CPU-only，沒有開任何 SYCL device queue、沒有跑任何 GPU kernel、沒有載入真 weights、沒有碰 TE XMX 實驗**；B70 保持開機、GPU idle（228 MiB）、owner 容器 healthy、0 zombie。host build ctest **23/23**、real-modules build ctest **24/24**、TE host tests **5/5**、`xpu_p43_dit_adapter_test` **190 assertions（0 failed）**、`xpu_p43_real_adapters_test` **25 assertions（0 failed）**。`/tmp/xuan-xpu-p45` 已清。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **Snapshot / 基準** | B70 `/tmp/xuan-xpu-p45/snap` = `/tmp/xuan-xpu-p41/snap` + `p42_pipeline_stages.patch`（clean）+ `p43_real_adapter_idit.patch`（clean）。**注意重現差異**：p41 snapshot 的 TE 樹是 phase 41 work（md5 `5dcdce64…`），不是 Phase 44 報告所寫「含 TE3」的樹；本階段依 Phase 44 證據（`p41_nimnim_fixes.patch` + `p44_te3_fixes_and_gate_race.patch` + 4 個 host-side 修復）把 TE 樹補齊到 Phase 44 狀態（md5 與 `xpu/phase44/work` 一致：`sycl_kernels.hpp 9cc3ac3f…`、`xmx_fastpath.cpp 85f54445…`、`xmx_inspec_probe.cpp d796f3fc…`、`sycl/sycl.hpp 07e17826…`）。全程 **沒有 commit**。 |
| **P6DiTBackend device 實作** | `xpu-pipeline/include/dit_adapter.hpp`：`DiTForwardArgs` 加 audio out 欄位（`out_audio_velocity`/`out_audio_velocity_numel`/`audio_numel`）；`P6DiTRuntime` POD vtable（open/close/reset/upload/embed_batch/text_rope/forward/forward_fp/last_error/user，無 SYCL 型別）；`P6DiTBackend(const P6DiTRuntime* = nullptr)`、`set_runtime`、`runtime()`、`has_runtime`、`runtime_user`、`nlayers`、`runtime_calls`。`xpu-pipeline/src/dit_adapter.cpp`：**真正的 forward 實作**（不是 stub/placeholder）——驗證 shape、組 segment mod_row table（implicit `[text|audio|video]` 或 caller 提供的 `H3SegmentDesc`）、patchify video（`(1,2,2)`，t,h/2,w/2,c,2,2）、pack audio（channel-major，`[2*T,32]`）、f32→bf16 RNE（上下界/NaN pass-through）、呼叫 runtime `reset → embed_batch(0 video,1 audio,2 text) → upload → forward_fp/forward → unpatchify + negate`（ComfyUI wrapper 的負號）→ 寫入 `out_velocity`；audio out（若有）寫入 `out_audio_velocity`（negate + unpack）。沒有 runtime 時（host build，weak `p6dit_runtime()` 為 nullptr）每個 method 回 `needs B70/SYCL device backend`（與 phase 43 相同行為，fail-closed）。**沒有改動任何 validated DiT 數學/參數**。 |
| **既有 DiT 來源 / 映射** | `xpu/phase6/p6_dit.cpp`（`extern "C"`：`p6_open/p6_reset/p6_upload/p6_embed_batch/p6_text_rope/p6_forward/p6_close/p6_last_error`；50-block dense + conditioning/refiner）、`xpu/phase13/p13b_dit.cpp`（`p13b_open/p13b_forward_fp/p13b_close`；exact-bf16 fp path）、`xpu/src/p5_dit_run.cpp` + `xpu/src/*`（p6 的底層 driver）。映射表見 §3。**CFG** 由 `RealDiTAdapter::forward_step_cfg` 兩次 forward + `v = v_pos + cfg*(v_pos − v_neg)`；`lock_audio` 由 sampler 與 audio CFG 處理；`reuse_kv` 仍只傳入 args（p6 無 KV cache，Phase 46 TODO）。 |
| **SYCL runtime TU** | `xpu/phase45/sycl_src/dit_p6_sycl_runtime.cpp`：thin vtable `p6dit_runtime()` → p6/p13b extern "C" API；`-DP6DIT_USE_P13B_FP=1` 時走 `p13b_open/p13b_forward_fp/p13b_close`（route forward 到 fp）。B70 `icpx -fsycl -O2 -std=c++20` 編譯 **rc 0**（兩種模式都 rc 0；符號 `U p6_open/p6_forward/...`、fp 模式加 `U p13b_open/p13b_forward_fp/...`）。`dit_adapter.cpp` 用 `icpx -fsycl -std=c++17` 編譯 **rc 0**（weak `p6dit_runtime` 為 `w`）。**只編譯，沒有開 queue、沒有執行**。 |
| **pipeline gaps（本階段做掉）** | (a) **audio velocity/CFG out pointer**：`module_interfaces.hpp` 新增 additive `IDiT::forward_step_cfg_audio(...)`（預設 delegate 到 `forward_step_cfg`、忽略 audio out——舊實作照編）、`IDiT::configure_audio_geometry(audio_t, audio_numel)`（預設 no-op）、`IDiT::audio_velocity_supported()`（預設 false）；`RealDiTAdapter` override：同一 pos/neg 兩 branch，video `v_pos + cfg*(v_pos−v_neg)`，audio `lock_audio ? a_pos : a_pos + cfg*(a_pos−a_neg)`；`CpuReferenceDiTBackend::forward` 填 audio out；`P6DiTBackend::forward` 從 p6 `out_a`（negate、channel-major unpack）填 audio out。pipeline Stage B1：若 `audio_velocity_supported()` 改走 `forward_step_cfg_audio(video_x, ..., v_pred_video, v_pred_audio)`，否則維持 phase 43 的 `forward_step_cfg`/`forward_step`。(b) **Stage D PCM 填充**：Stage D 配 PCM buffer（有 queue + allocator 就用 `StageBufferAllocator` 申請裝置 buffer，host-stub 用 host vector），`avae->decode(audio_x, 1, 2, latent_t, pcm_device)`，`AudioLatent::pcm = pcm_device`、`pcm_channels=2`、`pcm_samples = latent_t*800`（AudioVae hop_length），mux 之後 free（device path）；HostMux 收到 PCM。(c) **`SyclStageBufferAllocator` 真 queue path bind**：`Pipeline::prepare()` 在 `q_ != nullptr` 時 `mgr.set_allocator(&SyclStageBufferAllocator(q_))`（load/finish 經 allocator 申請/釋放 stage buffer），host-stub path（q_==nullptr）維持 phase 42 的 bookkeeping-only。(d) **`Pipeline::set_stage_buffer_allocator(StageBufferAllocator*)`** additive API（PCM / Stage D）。 |
| **host 驗證（CPU-only）** | host build（`XPU_BUILD_SYCL=OFF`、`XPU_PIPELINE_USE_REAL_MODULES=OFF`）：configure rc 0、build rc 0、**ctest 23/23 passed**。real-modules build（+`XPU_PIPELINE_USE_REAL_MODULES=ON`）：configure rc 0、build rc 0、**ctest 24/24 passed**（含 `xpu_p43_real_adapters_test` 25 assertions）。TE `tests/run_tests.sh`：**5/5 PASS → ALL HOST TESTS PASS**（含 `test_xmx_p41_repro`；全部是 g++ host stub + SYCL stub，沒有 queue）。`xpu_p43_dit_adapter_test` **190 assertions（0 failed）**：原 102 + Phase 45 的 P6 backend lifecycle/mapping（fake runtime）、shape validation/fail-closed、audio tail/segments、host fallback、`RealDiTAdapter` audio CFG blend、P6 audio out、pipeline PCM fill。 |
| **B70 狀態** | 開始：uptime 1 day 19:5x、GPU idle 228 MiB、owner 容器 healthy、zombie 0。結束（13:35Z? 2026-12-24 13:3x UTC / 21:3x CST）：uptime **1 day 20:55（連續、無 reboot）**、GPU idle（228 MiB、`xpu-smi` GPU util N/A、GPU memory 228 MiB）、owner 容器 healthy（open-webui / artex-gateway / artex-1 / artex-postgres-1 / artex-docker-socket-proxy-1，up 45 h）、zombie 0。**沒有停/重啟 owner 容器；沒有改 owner venv / `~/h3-intel` / 系統套件。** 本階段沒有執行任何 GPU kernel。 |
| **B70 `/tmp/xuan-xpu-p45`** | **已清**（`rm -rf`，確認 gone）；所有結果/patches/logs 已入 repo（§7）。`/tmp/xuan-xpu-p40`、`/tmp/xuan-xpu-p41` 沒動。 |
| **交付物** | `XPU_PORT_PHASE45.md`（本檔）、`xpu/phase45/patches/{p45_pipeline_idit_audio_pcm.patch,p45_tests_and_sycl_runtime.patch,p45_te3_host_fixes.patch}`、`xpu/phase45/work/`（pipeline / integration / TE 的最終檔）、`xpu/phase45/sycl_src/dit_p6_sycl_runtime.cpp`、`samples/p45_p6dit_backend/logs/`。**沒有 commit。** |

---

## 1. Snapshot 與基準

### 1.1 在 B70 上

```bash
cp -a /tmp/xuan-xpu-p41/snap /tmp/xuan-xpu-p45/snap
cd /tmp/xuan-xpu-p45/snap
patch -p1 < xpu/phase42/patches/p42_pipeline_stages.patch     # rc 0
patch -p1 < xpu/phase43/patches/p43_real_adapter_idit.patch  # rc 0
# TE3：p41 snapshot 的 TE 樹是 phase 41 work，不是 Phase 44 報告的 TE3 樹；
# 從 xpu/phase44/patches 補齊（NIMNIM p41fix + phase 44 gate/race fix），
# 再補 host-side 修復（test_xmx_p41_repro 的 <cstdlib>/using、probe 的 a_bytes_est、
# 移除 sycl_kernels.hpp 重複的 for_each_1d_dep）。
patch -p1 < xpu/phase44/patches/p41_nimnim_fixes.patch           # rc 0 (TE3)
patch -p1 < xpu/phase44/patches/p44_te3_fixes_and_gate_race.patch # rc 1（3 檔已 in TE3；probe 檔套部分）
# 手動: sycl_kernels.hpp 去重複 for_each_1d_dep；test_xmx_p41_repro.cpp 加 <cstdlib> + using namespace xpu_qwen3vl;
```

修正後的 TE 樹 md5 與 `xpu/phase44/work/xpu-qwen3vl-encoder/` 一致（見 §1.2）；host `tests/run_tests.sh` 5/5 PASS。

### 1.2 TE 樹的最終 md5（TE3 + Phase 44 host 修）

| 檔案 | md5 |
|---|---|
| `src/sycl_kernels.hpp` | `9cc3ac3fc63d7c56c1a51cddf90dff83`（= phase 44 work；含 `for_each_1d_dep` 一次） |
| `src/xmx_fastpath.cpp` | `85f5444511e3941b136bc4ae5b415f16`（= phase 44 work；TE3 static_assert canaries + GEMM→unpack event 依賴） |
| `tests/xmx_inspec_probe.cpp` | `d796f3fc23eac4a3b637285e64bdde6b`（= phase 44 work；`a_bytes_est`、range check、diag） |
| `tests/sycl_stub/sycl/sycl.hpp` | `07e1782686fb2dc6f464e1f610fc93ea`（= phase 44 work；`event`/`depends_on`） |
| `CMakeLists.txt` | `5012baefaddf22dc089d9839240da18a`（TE3：`test_xmx_p41_repro` 目標/ctest） |
| `tests/test_xmx_p41_repro.cpp` | 新增（TE3；+ `#include <cstdlib>`、`using namespace xpu_qwen3vl;`） |

> 說明：Phase 44 報告說 TE3 patch 在 p41 tree 上 clean apply（md5 `34183942…`）；**本次 p41 snapshot 的 TE 樹實際是 phase 41 work 的 md5 `5dcdce64…`（不含 TE3）**。本階段用 repo 的 `xpu/phase44/patches/p41_nimnim_fixes.patch`（md5 `de3cf0c1…`，40103 B）套上（clean, rc 0）後得到 TE3 的 `xmx_fastpath.cpp` 與 `xmx_inspec_probe.cpp`；再套 `p44_te3_fixes_and_gate_race.patch` 的部分 hunk（其 `sycl_kernels.hpp` 的 `for_each_1d_dep` 已由 TE3 patch 帶入→重複，手動去重複一次；probe 的 2 個 hunk 亦在 TE3 patch 內，乾淨）。這是「找回 Phase 44 狀態」的必要修復，已寫入 `xpu/phase45/patches/p45_te3_host_fixes.patch`（對 p41 tree `-p1` 套完後即 TE 最終樹）。**沒有改任何 DiT 或 TE 的數學/參數**。

---

## 2. 既有 validated DiT：來源與介面判讀

| 來源（Phase / 檔案） | 內容 | 與 phase 43 seam 的對應 |
|---|---|---|
| `xpu/phase6/p6_dit.cpp` | H3 DiT library：p5 driver 的 50-block loop + final layer；conditioning（`video_patch_proj` [5376×96]、`audio_patch_proj` [5376×32]、`condition_proj` [5376×5120] + token_refiner 2 blocks）；PackedLayout 語意（`[text|cond|ref|audio|video]`、mod_row = t_row*3+tag）；`extern "C"`: `p6_last_error/p6_open(ckpt,nlayers,with_top)/p6_close/p6_reset(h,S,M)/p6_upload(h,x_bf16,seg,nseg,M,tvals,cos,sin)/p6_embed_batch(h,kind,rows,n,out_bf16,ms)/p6_text_rope/p6_forward(h,vid_rows,nv,aud_rows,na,out_video_f32,out_audio_f32,ms)` | `P6DiTBackend::probe` → host 檢查；`stage` → `p6_open`（weights 上載）；`forward` → `p6_reset` + `p6_embed_batch(0/1/2)` + `p6_upload` + `p6_forward`；`release` → `p6_close` |
| `xpu/phase13/p13b_dit.cpp` | full-precision（exact-bf16、"gold operator"）DiT GEMM 路徑，`p13b_open`/`p13b_forward_fp(h, vr, nv, ar, na, out_v, out_a, ms)`/`p13b_close`；含 per-GEMM dequant+unrotate int8 ConvRot weights → bf16 GEMM；include p6_dit.cpp | runtime 的 `-DP6DIT_USE_P13B_FP=1` 模式：`p13b_open` + `p13b_forward_fp`（validated parity path，preferred） |
| `xpu/src/p5_dit_run.cpp`、`xpu/src/*`（`xpu_i8_gemm.cpp`、`fused_prologue_esimd.cpp`、`adaln_xpu.cpp`、`attn_*`、`p5_weight_rotate.cpp`、`p5_safetensors.hpp`） | Phase 5 driver / building blocks，p6 直接 include/依賴 | 不在本階段改動；由既有 libp6dit 建置流程提供 |
| `xpu/phase10/p10_long_dit.cpp`、`xpu/phase12/p10_long_dit_spark.cpp` | long-context / Spark chunked DiT（`p10_*` API） | **未接**；列為 Phase 46 可選 backend（S≥149k longctx） |
| `xpu/phase6/p6_layout.py`、`xpu/phase9/p9_run.py` | PackedLayout 數學語意（segments/unique_t/mod_row/rope/patchify/pack_audio/負號） | 本階段的 mapping（segment tag、patchify 順序、channel-major audio、velocity negate）逐項對齊 validated 語意，見 §3 |

**結論**：既有 DiT 是 device-only extern "C" library（icpx -fsycl + oneDNN + B70）。本階段**不改它**，以 `P6DiTRuntime`（POD vtable）隔離；`P6DiTBackend` 的 mapping/驗證是 host 可測的真实程式；SYCL runtime TU 是唯一直接碰 p6/p13b ABI 的檔案（thin vtable，不 include DiT 實作，不改數學）。

> **version note**：Phase 43 的 `P6DiTBackend` header 註解的「Device-only: compiled only when XPU_DIT_BACKEND_P6 is defined」沒有在 .cpp 出現；本階段常數與註解改為一致：`P6DiTRuntime` 以 weak `p6dit_runtime()` 解析（host build 為 nullptr → fail-closed；B70 把 `dit_p6_sycl_runtime.o` 連進來即真 runtime）。

---

## 3. P6DiTBackend 實作範圍與映射（Phase 45）

### 3.1 `DiTForwardArgs`（phase 45 欄位）

```cpp
struct DiTForwardArgs {
  const float* hidden; size_t hidden_numel;        // video latent [24,T,h,w] (+ audio tail 若有)
  const float* text_embed; int32_t text_len, hidden_size;   // TE hidden f32 [text_len,5376]
  const float* cond_video, cond_audio; const H3SegmentDesc* segments; int32_t n_segments;
  float sigma_v, sigma_a, t_v, t_a;
  float* out_velocity; size_t out_velocity_numel;  // video velocity，與 hidden 同 layout
  float* out_audio_velocity; size_t out_audio_velocity_numel; size_t audio_numel;  // phase 45
  int32_t latent_t, latent_h, latent_w; int32_t video_t, audio_t;
  float cfg_scale; const float* neg_text_embed; int32_t neg_text_len; bool lock_audio; bool reuse_kv;
};
```

### 3.2 `P6DiTRuntime` vtable（無 SYCL 型別）

```cpp
struct P6DiTRuntime {
  int (*open)(void** user_io, const char* ckpt, int nlayers, int with_top, std::string* err);
  int (*close)(void* user);
  int (*reset)(void* user, int S, int M);
  int (*upload)(void* user, const void* x_bf16, const int32_t* seg, int nseg, int M,
                const float* tvals, const float* cosf, const float* sinf);
  int (*embed_batch)(void* user, int kind, const void* rows, int n_rows, void* out_bf16, double* ms);
  int (*text_rope)(void* user, int n_text, const float* cosf, const float* sinf);
  int (*forward)(void* user, const int32_t* vr, int nv, const int32_t* ar, int na,
                 void* out_v, void* out_a, double* ms);
  int (*forward_fp)(...);       // p13b exact-bf16 validated path（優先）
  const char* (*last_error)(void* user);
  void* user;                   // opaque runtime state
};
extern "C" const P6DiTRuntime* p6dit_runtime() __attribute__((weak));   // nullptr on host builds
```

### 3.3 P6DiTBackend 的實際流程（`dit_adapter.cpp`，host 可測的 full test coverage）

1. **probe(path, err)**：需 runtime；空路徑失敗；檢查 vtable 的 entry points（open/reset/upload/embed_batch/text_rope/forward 或 forward_fp）；probed=true, staged=false（nlayers=50 預設）。
2. **stage(buf,bytes,err)**：需 probed；未 opened 時呼叫 `runtime.open(&user, ckpt, nlayers, 1, &rt_err)`（真實 runtime：`p6_open`/`p13b_open`，weights 上載；host fake：記錄呼叫）；成功 → opened/staged。device_buffer 參數不 dereference（weights 在 p6 runtime 內）。`plan_device_bytes()` 在無 runtime 時回 0；有 runtime 回保守常數（20 GiB int8 weights + 64 MiB scratch；真值待 Phase 46 量測，見 §6）。
3. **forward(args, err)**（fail-closed 驗證）：
   - `hidden`/`out_velocity` 非空、`out_velocity_numel >= hidden_numel`；`text_len>0 && text_embed`；`hidden_size == 5376`；`latent_t/h/w > 0`、`h/w` 偶數；timestep finite & ≥0；segment kind 合法（`H3SegmentKind` Text=0/CondVideo=1/RefAudio=2/Audio=3/Video=4）且 `0<=start<=stop`。
   - 幾何：`video_rows = latent_t*(latent_h/2)*(latent_w/2)`、`video_numel = video_rows*96`；`hidden_numel - video_numel` 必須是 32 的倍數（audio rows = tail/32；audio_t 若給定要等於 audio_rows/2）。
   - **layout**：`S = text_len + audio_rows + video_rows`；unique-t table：`{t_v, t_a}`（+ cond labels `max(t_v,0.999)` / `max(t_a,1.0)` 當 segments 有 cond rows），排序去重，pad 到 M ≥ 2（M_FIXED=2，p6 workspace 一次 sizing）。
   - **segments**：caller 提供 `H3SegmentDesc` 時直接用它的 (start,stop,kind_code) → `mod_row = t_row*3 + tag`（tag: video 0, text 1, audio 2；CondVideo→0、RefAudio→2；CondVideo 的 lab=max(t_v,0.999)、RefAudio 的 lab=max(t_a,1.0)）；沒有 segments 時 implicit layout = `[text(0..text_len) | audio(text_len..) | video(..)]`，tags 1/2/0。
   - **embed**：`p6_embed_batch(0, video_rows patchify(1,2,2) f32 [rows,96] → [rows,5376])`；`embed_batch(1, audio_rows [2*T,32] channel-major → [rows,5376])`；`embed_batch(2, text_rows f32 [text_len,5120] bf16-RNE → [rows,5376])`（text_embed 前 5120 欄；其餘 0）。產物按 `[text|audio|video]` 組 `x [S,5376]`。
   - **upload**：`p6_upload(x, seg triples, nseg, M, tvals, cos=nullptr, sin=nullptr)`（cos/sin 由 runtime 以 checkpoint `rope.inv_freq` + 幾何補；本階段 host/host-test 不驗 RoPE 表）。
   - **forward**：`vid_rows = [text_len+audio_rows .. S)`、`aud_rows = [text_len .. text_len+audio_rows)`；有 `forward_fp` 呼叫 `forward_fp`，否則 `forward`；`out_v` = f32 [video_rows,96]、`out_a` = f32 [audio_rows,32]。
   - **unpatchify + negate**：`out_velocity[c*T*h*w + t*h*w + (2i+di)*w + (2j+dj)] = -out_v[row (t,i,j)*96 + (c*2*2+di*2+dj)]`（與 validated `patchify_video` 的 row order 互逆，ComfyUI wrapper 的負號 `[-video_out]`）。
   - **audio out**（若有 `out_audio_velocity`）：`out_audio_velocity[(c*2+ch)*T_a + t] = -out_a[(ch*T_a+t)*32 + c]`（channel-major，與 `pack_audio` 互逆）。
4. **release()**：`runtime.close(user)`，opened/probed/staged=false。

**測試覆蓋（fake runtime）**：probe 成功/空路徑拒、stage 開一次、`has_runtime/hidden_size/plan>0`、video-only forward（S=text+4、M≥2、2 次 embed、2 segments tags 1/0、forward_fp 4 rows）、unpatchify/negate 取樣點（out[0]=0、out[1]=−1e-5、out[16]=−4e-5）、release/close；shape validation（`out_velocity_numel<hidden`、hidden_numel 不合幾何、text 缺、hidden_size≠5376、負 sigma、null hidden、latent 未設）皆拒；runtime failure 訊息傳遞與復原；audio tail（audio_t=2、4 audio rows、3 次 embed、segment tag 2、forward 收 4 audio rows）、壞 kind 拒、audio_t 不一致拒、tail 非 32 倍數拒；host fallback（無 runtime：probe/stage/forward 皆 fail、plan 0、RealDiTAdapter  propagated）；RealDiTAdapter CFG over P6 fake（2 forwards、blend）；audio CFG blend（`cfg*(a_pos−a_neg)`、lock_audio→a_pos、cfg=1 單 branch）；P6 audio out = −audio rows。

### 3.4 SYCL runtime TU（`xpu/phase45/sycl_src/dit_p6_sycl_runtime.cpp`）

- 只宣告 p6/p13b `extern "C"` ABI，**不 include `p6_dit.cpp`**（避免把 DiT 實作/數學拉進 pipeline TU）。
- `p6dit_runtime()` 回傳 static `P6DiTRuntime`：`open` → `p6_open`（或 `p13b_open` with `-DP6DIT_USE_P13B_FP=1`）、`reset` → `p6_reset`、`upload` → `p6_upload`、`embed_batch` → `p6_embed_batch`、`text_rope` → `p6_text_rope`、`forward` → `p6_forward` / `p13b_forward_fp`、`close` → `p6_close`/`p13b_close`、`last_error` → `p6_last_error`/`p13b_last_error`；`user` = 靜態 `RtState{h,fp}`。
- **B70 編譯（未執行）**：`icpx -fsycl -O2 -std=c++20 -fPIC -I xpu-pipeline/include -I xpu-superbuild/common -c dit_p6_sycl_runtime.cpp` → **rc 0**（8776 B .o）；`-DP6DIT_USE_P13B_FP=1` → **rc 0**（符號檢查：`U p13b_open/p13b_forward_fp/p13b_close/p13b_last_error` + `U p6_reset/p6_upload/p6_embed_batch/p6_text_rope/p6_forward/p6_close`）；`dit_adapter.cpp` 用 `icpx -fsycl -std=c++17` → **rc 0**（weak `p6dit_runtime` 為 `w`）。**沒有開 SYCL device queue、沒有執行、沒有 load 真 weights。**
- 使用方式（Phase 46）：把 `libp6dit.so`（phase 8/13 build：`icpx -fsycl … src/p6_dit.cpp -o build/libp6dit.so -ldnnl -ldl`）與 `dit_p6_sycl_runtime.o` 連進 pipeline binary；`P6DiTBackend backend;` 在 B70 build 會自動取得 `p6dit_runtime()`；`RealDiTAdapter(&backend)`。**注意**：`p6_open` 會真的載入 weights（約 21 GB safetensors），這在 Phase 45 沒有執行 → Phase 46 才做。

---

## 4. Pipeline gaps 狀態（全表）

| gap | 本階段狀態 | 位置 / 驗證 |
|---|---|---|
| **audio velocity / CFG out pointer** | **已做（host 可測）**：`IDiT::forward_step_cfg_audio`（additive，預設 delegate）、`configure_audio_geometry`（預設 no-op）、`audio_velocity_supported()`（預設 false）；`RealDiTAdapter` override（兩 branch、video/audio blend、lock_audio a_pos）；`DiTForwardArgs` 加 audio out 欄位；`CpuReferenceDiTBackend` 與 `P6DiTBackend` 填 audio out；pipeline Stage B1 有 audio 時走 `forward_step_cfg_audio`。 | `module_interfaces.hpp`、`dit_adapter.hpp/.cpp`、`xpu_pipeline.cpp`；`xpu_p43_dit_adapter_test` 有 20+ 個 audio CFG/P6 audio out assertions PASS |
| **Stage D PCM 填充** | **已做（host test）**：配 PCM buffer（`StageBufferAllocator` when q_ + allocator；host-stub host vector）；`avae->decode(..., pcm_device)`；`AudioLatent::pcm = pcm_device`、`pcm_channels=2`、`pcm_samples=latent_t*800`；mux 後 free（device path）；HostMux 收 PCM。 | `xpu_pipeline.cpp`；`test_phase45_pipeline_pcm_fill`：RecordingMux 看到 `AudioLatent::pcm != nullptr`、`pcm_channels==2`、`pcm_samples==1600`、第一個 PCM 值 0.25（decode 寫入）PASS |
| **`SyclStageBufferAllocator` 真 queue path bind** | **已做（compile only）**：`Pipeline::prepare()` 在 `q_ != nullptr` 時 `mgr.set_allocator(&SyclStageBufferAllocator(q_))`（run_all_stages 的 load/finish 走 alloc/free）；host-stub 路徑維持 phase 42 行為。 | `xpu_pipeline.cpp` §prepare；沒有 queue，所以 host tests 只覆蓋「q_==nullptr 沒有 allocator」的路徑（phase 43 已有 Sycl allocator 無 queue fail-closed test） |
| **`Pipeline::set_stage_buffer_allocator`** | 新增 additive API（PCM / Stage D；not owned）。 | `module_interfaces.hpp`、`stage_plan_manager.hpp` |
| **`DiTForwardArgs::reuse_kv`** | 仍是傳入 args；p6 沒有 KV cache；**未消費**（Phase 46 TODO；`H3SampleConfig::reuse_kv` 在 pipeline 也固定 false）。 | 文件列明 |
| **Stage C / B2 two_pass** | 仍空（`if (two_pass)` only timing）；**未做**（Phase 46）。 | 文件列明 |
| **`build_and_inject_real_modules` 注入 `HostDiT`** | **仍注入 HostDiT stub**（real-modules build 有 real TE/audio/video VAE adapters、P3 real adapters smoke PASS），但 DiT 在 real-modules 注入路徑仍是 stub；`RealDiTAdapter`+`P6DiTBackend` 是 caller 自行 set。**未改**（本階段把 P6DiTBackend 做成真 runtime，caller 可在 Phase 46 把注入改成 `RealDiTAdapter(&P6DiTBackend(...))`）。 | 文件列明 |
| **真 weights plan 數字** | 仍是 phase 42 的 B70 類比常數（TE 24,320 MiB、DiT 20,000 MiB、video VAE 15,872 MiB、audio VAE 358 MiB）+ P6 保守 plan（20 GiB + 64 MiB）；**真量測待 Phase 46**。 | 文件列明 |
| **Stage A/staged VRAM plan / CLI wiring** | 保持不變（phase 42/43 的 `xpu_pipeline_stages_test`、`xpu_pipeline_integration_test` 仍 PASS：115 / 41 assertions）。 | ctest |

---

## 5. CFG / audio / PCM / stage 細節

### 5.1 audio CFG 契約（與 Stage A 一致）

- `cfg_on = cfg_active && cfg != 1.0 && !neg_text_embed.empty()`（Stage A 建 negative branch）。
- `RealDiTAdapter::forward_step_cfg_audio`：pos branch（`cfg_scale=1`）→ neg branch（`cfg_scale=cfg`）→ `video = v_pos + cfg*(v_pos − v_neg)`；`lock_audio ? audio = a_pos : audio = a_pos + cfg*(a_pos − a_neg)`。cfg=1/no neg → 單 pos branch，audio = a_pos；無 audio geometry/out → delegate 到 `forward_step_cfg`（video-only，phase 43 identity）。
- `configure_audio_geometry(audio_t, audio_numel)`：pipeline 在 B1 之前呼叫（`latent_t`, `audio_numel`，pipeline 的 `audio_numel = 32*2*latent_t` 預設）。
- 相容性：`DiTPlaceholder`、`HostDiT`、任何既有 `IDiT` 不需改（additive 預設實作；default `forward_step_cfg_audio` 忽略 audio out；`audio_velocity_supported()` 預設 false → pipeline 走 phase 43 路徑）。

### 5.2 ReDiT/P6 audio velocity 定義

- `DiTForwardArgs::audio_numel`：audio latent 的音素數（`32*2*T_a`）。audio out 為 [32,2,T_a] layout（與 audio latent 同，channel-major 是真實 p6 rows 的 `pack_audio` 互逆；p6 原始 `out_a` rows 是 `(ch*T+t) × 32`，本階段 unpatchify 回 `[32,2,T_a]`）。
- `CpuReferenceDiTBackend`：audio out = deterministic model（hidden tail if audio_numel<=hidden_numel else hidden[i % hidden_numel]；+ timestep + text gain），只在 caller 提供 `out_audio_velocity` 時填。
- `RealDiTAdapter`：hidden buffer 是 video-only 時傳 `args.audio_numel=0`（不是 audio latent tail）→ CPU reference 用 video hidden 的循環模型；P6Backend 的 audio out 來自 p6 `out_a` 的 negate/unpack（不依賴 `args.audio_numel`）。
- **pipeline Stage B1**：`v_pred_audio_device` 現在可被 DiT 填（若 `audio_velocity_supported()`）；否則維持 0 → sampler 的 audio stream 不變（host stub 路徑仍是零導出）。sampler 的 `euler_step` 為 `lock_audio` 時不動 audio。

### 5.3 PCM

- `AudioVaeXpu` hop_length 預設 800（`AudioVaeConfig`，7 upsample rates 5,5,2,2,2,2,2）；pipeline Stage D 用 `pcm_samples = latent_t * 800`、`channels=2`，與 ComfyUI 的 `[B,2,T_a*800]` 一致。
- Host-stub 路徑：`avae->decode` 回 `needs B70/SYCL`（HostAudioVae）→ 在 decode 失敗前 PCM host vector 已配好，失敗回傳 `audio decode failed: ...`；`test_phase45_pipeline_pcm_fill` 用 fake AudioVae（success，寫 marker）驗證 PCM 接上 mux。
- Device path（未跑）：`StageBufferAllocator::alloc("stage_d_pcm", 2*pcm_samples*4 bytes)` → `decode(..., pcm_device)` → mux → `free(pcm_device)`；HostMux 的 PCM pointer 是 device USM（需要 host-visible 才能 mux——見 §6 缺口）。

---

## 6. 剩餘 gaps / Phase 46 建議（安全 GPU 驗證計畫）

### 6.1 尚未在 B70 執行的事（CPU-only 的邊界）

- 沒有開任何 SYCL device queue / 沒有跑 kernel / 沒有 load 真 weights；`P6DiTBackend` 的真實 `p6_open/p6_forward/p13b_forward_fp` 路徑**只編譯、沒執行**。`dit_p6_sycl_runtime.o` 與 `dit_adapter_sycl.o` 已確認可在 icpx -fsycl 下編譯、符號對應。
- 沒有 B70 build 的 SYCL target（`XPU_BUILD_SYCL=ON`）'s pipeline link；`libp6dit.so` build/ link 流程沿用 phase 8/13（見 §3.4 及 `xpu/phase8`/`xpu/phase13` build 指令）。

### 6.2 已知缺口（誠實列）

1. **HostMux 的 device PCM**：Stage D device path 的 `AudioLatent::pcm` 是 device USM pointer，HostMux（`xpu_missing::Muxer`）需要 host-visible PCM（要 `q.memcpy` 到 host buffer 或 pinned staging）；Phase 46 要在 decode 後加 `q.memcpy(host_pcm, pcm_device, …)`，mux 後 free。本階段只做 host-stub 路徑（host vector）+ device buffer alloc/free 的結構。
2. **RoPE 表 / text_rope**：`P6DiTBackend::forward` 傳 `cos=nullptr/sin=nullptr` 給 runtime 的 `upload`；真實 runtime 需要在 `upload` 前補 `p6_text_rope` + 幾何 cos/sin（用 checkpoint `rope.inv_freq`；validated `p6_layout.rope_cos_sin` 對齊）——目前 runtime TU 的 `upload` 直接轉 `p6_upload`，**cos/sin 為 nullptr 會讓 p6 的 RoPE 表是零** → Phase 46 必須在 runtime 的 `upload` 內 build RoPE 表（或由 `text_rope` + geometry 產生），**不要跳過**。
3. **cond rows / FL2VA / Ref2VA**：`P6DiTBackend` 只支援 implicit layout（`[text|audio|video]`）+ caller 給予 segments（CondVideo/RefAudio 的 kind 用 cond label）；cond rows 的 embed 需要 caller 的 cond latents（`cond_video/cond_audio`）— 目前沒有把 cond rows 加入 `x`（T2VA 不需要）；FL2VA/Ref2VA Phase 46 要擴充。
4. **audio out 只在 video-only hidden 的 pipeline**：`AudioLatent::pcm` 與 sampler 的 `audio_x` 需要 `audio_numel=32*2*latent_t`；目前 pipeline 的 `v_pred_audio_device` 是 host vector size `audio_numel`（32*2*latent_t，不是 Stage A 的 `sa.audio_numel` 也可能不同——兩者預設同式）；pipeline 的 `video_x_device` 是 host vector of video_numel（不含 audio tail）→ `P6DiTBackend::forward` 的 `hidden_numel` 只有 video rows 時 audio_rows=0（audio out 不被寫、sampler 的 euler 對 audio 是 0 更新）→ **Phase 46 要接上 audio stream 的 latent/velocity**（pipeline 目前把 audio_x/audio 分開，P6 需要 audio rows；設計上 `DiTForwardArgs::hidden` 可含 audio tail = video_numel+audio_numel）。
5. **`P6DiTBackend::plan_device_bytes`**：20 GiB+64 MiB 保守常數，不是真量測；Phase 46 要從 checkpoint tensor bytes / p6 workspace 實測（B70 上）。
6. **`real-modules` 注入路徑仍 HostDiT**；`xpu-pipeline/CMakeLists.txt` 尚未把 `xpu-p6dit-sycl` 當成 target（本階段用 `xpu/phase45/sycl_src` + 手動編譯）。
7. **reuse_kv / two_pass / Stage C/B2**：未做（phase 43/42 遺留）。
8. **p6 text_embed 是 5376 vs p6 TEXT_DIM=5120**：`P6DiTBackend` 取 text_embed 前 5120 欄（TE 的 hidden 是 5376 的 hidden_size，但 p6 的 condition_proj 輸入是 5120）；Phase 46 需要確認 TE 輸出對應 `TEXT_DIM=5120`（p6_run 用 `cond.bf16 [L,5120]`，TE 的 Qwen3VL hidden_size = 5120（p6_te.py），不是 5376）。本階段 host test 以 5376 欄位（hidden_size=5376）模擬（前 5120 使用）。→ **Phase 46 明確檢查**。
9. **`test_p43_dit_adapter.cpp` 的 compile 依賴**：測試檔用了 `MiB`（`static constexpr size_t MiB`）與 `H3SampleConfig` 等既有符號；新增的 `FakeP6State` 是 globals（test 內 static），不會影響其它 TU。
10. **`SyclStageBufferAllocator` 真 queue path** 在 host build 不能實際 alloc（q_ 只在 `bind_queue` 後非 null；host stub tests 沒 bind queue）→ 到 Phase 46 要在 B70 開 queue 後測 stage buffer alloc/free 與 PCM device buffer。

### 6.3 Phase 46 安全 GPU smoke 計畫（最小 shape / gated）

1. **編譯 build**：B70 `source /opt/intel/oneapi/setvars.sh`；`CXX=icpx cmake -S xpu-superbuild -B build_b70_46 -DXPU_BUILD_SYCL=ON …`（或沿用 phase 14 的 SYCL build 指令）；把 `xpu/phase45/sycl_src/dit_p6_sycl_runtime.cpp` 加入 pipeline target（`-DP6DIT_USE_P13B_FP=1` 為先）；把 `libp6dit.so`（phase 8/13 build script）link 進測試 binary。
2. **最小 shape 的 gated P6 runtime smoke（不載入真 weights）**：用 fake p6 ABI 的 shared library stub（或 `libp6dit.so` 的 minimal `p6_open/p6_reset/...` stub）在 B70 上先驗證 vtable/call 序列；`p6dit_runtime()` + `P6DiTBackend` probe/stage/forward（shape T=1,h=4,w=4,text=3、S=7、M=2）→ 應 call open/reset/embed×2/upload/forward_fp/close；**無 GPU VMEM 大 alloc**。
3. **真 weights 最小 B70 smoke（gated，一次一個 process）**：load ckpt `minimax_h3_ref2va_pruned_int8_convrot.safetensors`（21 GB）→ `p6_open(ckpt, nlayers=50, with_top=1)` → `p6_reset(S,M)`（S 最小：text 3 + audio 4 + video 4 = 11；video T=1,h=2,w=2 → rows 1（h/2*w/2=1）→ 96 floats；audio_t=2 → 4 rows；S=3+4+1=8；M=2）→ `p6_forward`；量 VRAM、確認 finite、reset count 前後 0→0、無 Oops/zombie；輸出與 p13b fp JSON parity 對照（tiny shape 只做 **smoke**，不是品質）。
4. **step-by-step 真 grep 計畫**：先用 `P6_DUMP_*` 環境變數（phase 6 已有）與 `xpu/phase46` driver 記錄 1 個 sampling step 的 velocity；再跑 S=7/16/30 對 gold（既有 phase 36/39 gold）的 relL2 與 Phase 39/44 的 5.9e-4 比較——**不得改 DiT 數學**。
5. **pipeline standalone**：`xpu-pipeline` 用 `bind_queue` + S=… minimal T2VA（steps=1、cfg=1）→ Stage B1 `P6DiTBackend` real → Stage D decode（video VAE decoder adapter 尚缺；audio VAE decode 有 real adapter）→ mux。PCM device path 需先補 host-visible copy（§6.2 item 1）。
6. **每次 GPU job 前後**：`grep -c 'Engine reset'`（dmesg ring）、`ps -eo stat | grep ^Z`、owner 容器 healthy、xpu-smi、uptime；一個 GPU job 一個 process；reset 增長就 STOP（rc 99）；跑前先做 §6.2 item 2 的 fake-runtime smoke；真 weights 放最後。
7. **Ref2VA/FL2VA cond rows**（如果時間）→ §6.2 item 3；`audio tail` pipeline（§6.2 item 4）→ 先做 `DiTForwardArgs::hidden` 含 audio tail 的 host test，再 B70 smoke。

---

## 7. 驗證記錄（B70，CPU-only）

| 檢查 | 指令 | 結果 |
|---|---|---|
| host configure | `cmake -S . -B build_host45 -DXPU_BUILD_SYCL=OFF -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON -DXPU_VAE_USE_ONEDNN=OFF` | **rc 0** |
| host build | `make -C build_host45 -k -j8` | **rc 0**（0 errors） |
| host ctest | `ctest --test-dir build_host45 --output-on-failure` | **23/23 passed**（含 `xpu_p43_dit_adapter_test` 190 assertions；`xpu_pipeline_stages_test` 115、`xpu_pipeline_integration_test` 41） |
| real-modules configure | `cmake -S . -B build_real45 … -DXPU_PIPELINE_USE_REAL_MODULES=ON` | **rc 0** |
| real-modules build | `make -C build_real45 -k -j8` | **rc 0**（0 errors） |
| real-modules ctest | `ctest --test-dir build_real45 --output-on-failure` | **24/24 passed**（含 `xpu_p43_real_adapters_test` 25 assertions） |
| TE host tests | `cd xpu-qwen3vl-encoder && OUT=… bash tests/run_tests.sh` | **5/5 PASS → ALL HOST TESTS PASS**（kernels_oracle/tiling/emulation/end_to_end/xmx_p41_repro） |
| SYCL runtime compile | `icpx -fsycl -O2 -std=c++20 -fPIC -c dit_p6_sycl_runtime.cpp`（p6 / p13b fp 兩模式） | **rc 0 / rc 0**（只有編譯，無執行） |
| dit_adapter SYCL compile | `icpx -fsycl -std=c++17 -fPIC -c dit_adapter.cpp` | **rc 0** |
| audit | `nm -C` runtime .o → `U p6_open/p6_reset/p6_upload/p6_embed_batch/p6_text_rope/p6_forward/p6_close/p6_last_error`；fp 模式加 `U p13b_open/p13b_forward_fp/p13b_close/p13b_last_error`；dit_adapter.o → `w p6dit_runtime` | 符合 |
| patch dry-run（對 phase 43 state：`/tmp/xuan-xpu-p45/base/snap`） | `patch -p1 --dry-run < xpu/phase45/patches/p45_pipeline_idit_audio_pcm.patch`、`…/p45_tests_and_sycl_runtime.patch`、`…/p45_te3_host_fixes.patch` | 全部 clean apply（rc 0） |
| B70 狀態（開始/結束） | uptime 1 day 19:5x → 1 day 20:55（連續、無 reboot）；GPU idle 228 MiB；owner 容器 healthy（open-webui / artex-gateway / artex-1 / artex-postgres-1 / artex-docker-socket-proxy-1 up 45 h）；zombie 0；**沒有開 GPU、沒有 reset** | 同上 |

**沒有執行**：任何 GPU kernel、任何 SYCL device queue、任何真 weights load（`p6_open`/`p6_forward`/`p13b_forward_fp` 只編譯、不執行）；沒有跑真 weights parity；沒有動 TE XMX 實驗（TE3 樹保持已驗證狀態，host tests 5/5）；沒有停/重啟 owner 容器；沒有改 owner venv / `~/h3-intel` / 系統套件。

---

## 8. 交付物 / repo 佈局

- `XPU_PORT_PHASE45.md`（本檔）
- `xpu/phase45/patches/`：
  - `p45_pipeline_idit_audio_pcm.patch`（4 files：`xpu-pipeline/include/dit_adapter.hpp`、`include/module_interfaces.hpp`、`src/dit_adapter.cpp`、`src/xpu_pipeline.cpp`；對 phase 43 state `-p1` clean；含 P6DiTBackend 實作、audio velocity/CFG、PCM、allocator bind）
  - `p45_tests_and_sycl_runtime.patch`（9 files：`xpu-pipeline/tests/sycl_src/dit_p6_sycl_runtime.cpp`、`xpu-pipeline-integration/tests/test_p43_dit_adapter.cpp`（+Phase 45 tests）、TE 樹的 phase 44 修補（TE3 host fixes））
  - `p45_te3_host_fixes.patch`（7 files，對 **p41 tree**（phase 41 work）`-p1`：TE3 patch 後 + `sycl_kernels.hpp` 去重複 + `test_xmx_p41_repro.cpp` `<cstdlib>`/using）
- `xpu/phase45/work/`：最終檔（`xpu-pipeline/{include,src}` 4 檔 + `xpu-pipeline-integration/{include,src,tests}` 3 檔 + `xpu-qwen3vl-encoder/{CMakeLists.txt,NOTES-IMPL.md,include,src,tests}`）
- `xpu/phase45/sycl_src/dit_p6_sycl_runtime.cpp`：SYCL runtime TU（p6/p13b vtable；只編譯未執行）
- `samples/p45_p6dit_backend/logs/`：`logs_configure_{host,real}45.txt`、`logs_build_{host,real}45.txt`、`logs_ctest_{host,real}45.txt`、`logs_te_run_tests45.txt`、`logs_p43_dit_adapter_test45.txt`（190 assertions）、`logs_p43_real_adapters_test45.txt`（25 assertions）、`ctest_list_host45.txt`
- **沒有 commit**；**沒有動 bot-2**；沒有動 phase 1–44 舊檔（只新增 `xpu/phase45/`、`XPU_PORT_PHASE45.md`、`samples/p45_p6dit_backend/`）。
- B70 `/tmp/xuan-xpu-p45` **已清**（確認 gone）；`/tmp/xuan-xpu-p40`、`/tmp/xuan-xpu-p41` 沒動。

---

## 9. 結論 / 下一步

- Phase 43 的 `P6DiTBackend` 從「宣告」變成「真實 backend seam」：host build 仍 fail-closed（`needs B70/SYCL`），B70 SYCL build 以 `p6dit_runtime()` 接到既有 validated p6/p13b extern "C" API（`p6_open/p6_reset/p6_upload/p6_embed_batch/p6_text_rope/p6_forward/p6_close`、`p13b_open/p13b_forward_fp/p13b_close`）；DiT 數學/參數不動，mapping 對齊 validated PackedLayout 語意（patchify (1,2,2)、channel-major audio、tag 0/1/2、negate velocity）。
- pipeline 的 audio velocity/CFG out pointer、Stage D PCM 填充、`SyclStageBufferAllocator` queue path bind 都已補上（host 可測），但真 GPU 路徑（RoPE 表、device PCM host-visible copy、audio tail、真 weights `p6_open`、cond rows）留給 Phase 46（§6）。
- **Phase 46 第一件事**：B70 SYCL build 把 `libp6dit.so` + `dit_p6_sycl_runtime.o` 連進 pipeline，先跑 fake-runtime smoke，再 gated 真 weights 最小 shape（S 最小、一次一 process、前後 reset/zombie/healthy 檢查）；非必要不跑大 shape。

