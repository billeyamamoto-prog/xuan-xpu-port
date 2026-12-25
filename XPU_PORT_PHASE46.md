# XPU 第四十六階段：P6DiTBackend 剩餘 gaps 收尾與真 weights 最小 shape gated smoke（Phase 46，item 132）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）
前置：`XPU_PORT_PHASE45.md`（P6DiTBackend device seam、SYCL runtime TU、audio velocity/CFG out pointer、Stage D PCM 填充、SyclStageBufferAllocator queue path bind；host ctest 23/23、real-modules 24/24、TE host 5/5、dit_adapter 190 assertions、real adapters 25）、`XPU_PORT_PHASE44.md`（TE3/p41fix overlay、B70 gated probe 13/13、xmxbf16 真 weights）。

**本階段一句話**：在 B70 `/tmp/xuan-xpu-p46`（**沒有動 bot-2、沒有 commit**）把 Phase 45 列的 remaining gaps 在 CPU/host 做完——**RoPE 表 runtime 填充**（PackedLayout 位置格 + checkpoint `rope.inv_freq`，與 validated `p6_layout.py` 逐值對齊）、**device PCM 的 host-visible copy**（`SyclStageHostBufferAllocator` + `pcm_copy_device_to_host` + Stage D 接線）、**audio tail 與 cond rows 接入**（audio latent tail [32,2,T_a] 的 embed/velocity out；CondVideo/RefAudio segments 的 embed/positions/segment triples）——新增 Phase 46 host tests（adapter test 190 → **266 assertions**、0 failed）；保持 host ctest **23/23**、real-modules **24/24**、TE host **5/5**、real adapters **25** 全 PASS。然後做 **真 weights p6_open 最小 shape gated GPU smoke**（一次、單 process、單 handle、`timeout 120s`/gate）：`libp13bdit.so`（p6+p13b，exact-bf16）經 `P6DiTRuntime` vtable → `P6DiTBackend`，minimal shape `text_len=3, T=1, h=4, w=4, audio_t=2`（S=11、M=2）→ **open 14.1 s、forward 4.05 s、video[512] finite maxabs 32.60 rms 7.95、audio[128] finite maxabs 11.72 rms 2.36、VRAM peak 20,943 MiB、dmesg reset 0→0、Oops 0→0、zombie 0、owner 容器 healthy、GPU idle（228 MiB）**；gate **PASS**。期間發現兩個實作/工具 bug（`p13b_last_error` 符號不存在；icpx 2026.2.1 `-O2` 對 audio-out 寫入 loop 的 miscompile，以 `-fno-strict-aliasing` 解決並記錄）與一個 preflight 估算（weights 19.53 GiB + workspace ≈ 0.01 GiB + p13b scratch 0.29 GiB < 28 GiB）。**沒有跑 full pipeline / 大 shape / 真長影片 / owner TE、VAE gold / 其他大模型**；沒有停/重啟 owner 容器；沒有改 owner venv / `~/h3-intel` / 系統套件。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **Snapshot / 基準** | B70 `/tmp/xuan-xpu-p46/snap` = `/tmp/xuan-xpu-p41/snap` + `p42_pipeline_stages.patch` + `p43_real_adapter_idit.patch` + `p45_pipeline_idit_audio_pcm.patch` + `p45_tests_and_sycl_runtime.patch`（皆 clean apply，rc 0）。Phase 45 的 snapshot 已不在（`/tmp/xuan-xpu-p45` 已清），本階段從 p41 snapshot + 4 個 patch 重建 Phase 45 狀態，並在其上做 Phase 46；**patch dry-run 對該 Phase 45 狀態皆 clean（rc 0）**。全程**沒有 commit**、沒有動 bot-2。 |
| **gap 1：RoPE 表 runtime 填充** | `dit_adapter.hpp` 新增 `P6RoPEPlan`、`p6_rope_positions()`（T2VA 版）與 `p6_rope_positions_segments()`（帶 caller segments 的 cond rows 版）、`p6_rope_cos_sin()`（positions + `inv_freq[16]` → cos/sin [S,48] f32，與 validated `rope_cos_sin` 相同 float64 運算）；`dit_adapter.cpp` 新增 `p6_rope_positions_segments()` + `P6RoPEPlan.p6_rope_build()`（PackedLayout position grid：text=`arange(text_len)`、audio=channel-major stereo（t 遞增、w 釘在 frame grid 兩極）、video=2×2 patch frame grid（t 用 `FRAME_RESCALE*FRAME_PER_TOKEN[k%5]`，cursor=`text_len` 與 audio 相同）、cond 版：CondVideo=keyframe-style cond block `cond_t=text_len+FRAME_RESCALE*sub_index`、RefAudio=`_audio_grid`）。`P6DiTRuntime` vtable 新增 optional `rope_inv_freq(user, float[16])`：SYCL runtime TU 在 `open` 後從 safetensors header 讀 `rope.inv_freq`（f32 [16]）（`read_rope_inv_freq`，不 mmap 21 GB 檔）；`P6DiTBackend::probe/stage/forward` 抓 inv_freq，**缺 inv_freq 時 forward fail-closed**（不再傳 nullptr → 零表＝沒有 RoPE 的 Phase 45 行為）。`forward` 把 cos/sin [S,48] 傳入 `p6_upload`、text cos/sin [text_len,48] 傳入 `p6_text_rope`。**對照 validated `p6_layout.py`（owner venv torch 2.15.0+xpu，唯讀）：3 組 geometry（text=3 T=1 h=4 w=4 at=2；text=5 T=2 h=8 w=8 at=4；text=7 T=3 h=6 w=10 at=5）cos/sin/tcos/tsin 最大絕對誤差 6.26e-7（float32 精度）— PASS。** |
| **gap 2：device PCM 的 host-visible copy** | `stage_plan_manager.hpp/.cpp`：新增 `SyclStageHostBufferAllocator`（`sycl::malloc_host` 的 host-visible pinned USM，queue-bound；無 queue 時 host malloc）與 `pcm_copy_device_to_host(const float* dev, float* host, size_t n, err)` 及 queue overload（`q->memcpy` + `wait`；host-stub 是 memcpy）。`xpu_pipeline.cpp` Stage D：無 queue→host vector（Phase 45 行為）；queue+caller `pcm_allocator`→decode 進 allocator buffer，再 `pcm_copy_device_to_host(q_, pcm_device, pcm_staging, …)` 拷到 host-visible staging，**mux 看到 host-visible 指標**，mux 後 free；queue 無 caller allocator→`SyclStageHostBufferAllocator`（`malloc_host`）直接給 host-readable PCM。audit 失敗路徑都 free。host tests：host-visible allocator、no-queue copy、queue copy、pipeline Stage D PCM fill（mux 看到 0.75）PASS。 |
| **gap 3：audio tail 與 cond rows 接入** | `DiTForwardArgs` 新增 additive `cond_video_numel`/`cond_audio_numel`。`P6DiTBackend`：**audio tail**（hidden 尾端 `[32,2,T_a]`，audio_rows=tail/32，必須 2*T_a、`audio_t` 一致或 fallback `set_audio_frames`）→ `embed_batch(1)`、segments `[text|cond|audio|video]` 的 audio tag 2、`forward_fp` 收 4 audio rows、audio velocity out = −audio rows（channel-major unpack）；`describe_layout()`（additive，無 device）回報 rows（text/video/audio/cond_video/cond_audio）、S、M、n_segments。**cond rows**：caller `H3SegmentDesc` 有 `CondVideo`（tag 0、label `max(t_v,0.999)`）與 `RefAudio`（tag 2、label `max(t_a,1.0)`）→ `p6_cond_rows_from_segments` 驗證表是 `[text|cond|audio|video]` 連續 partition、cond 必須緊接 text、audio 必須緊接 cond；`cond_video` latent（C-major video latent，每 CondVideo 數個 block，patchify 後 `embed_batch(0)`）與 `cond_audio` latent（`[32,2,T]`，pack_audio 後 `embed_batch(1)`）embed 到 segment 的 start offsets；缺 cond latent → fail closed。`p6_rope_positions_segments` 給 cond rows 的 position grid；`p6_make_mod_table` 的 RefAudio label 修正為 `max(t_a,1.0)`（原本內層條件碼寫死）。cond 的數學/embedding 語意依 validated `p6_layout.py`，**沒有改 DiT 數學**。 |
| **host 驗證（CPU-only）** | host build（`XPU_BUILD_SYCL=OFF`、`XPU_PIPELINE_USE_REAL_MODULES=OFF`）：configure rc 0、build rc 0、**ctest 23/23 passed**；real-modules build：build rc 0、**ctest 24/24 passed**；TE `tests/run_tests.sh` **ALL HOST TESTS PASS（5/5）**；`xpu_p43_dit_adapter_test` **266 assertions（0 failed）**（原 190 + Phase 46 的 76）；`xpu_p43_real_adapters_test` **25 assertions（0 failed）**；**g++ -O2** host build 的 adapter test 亦 **266/266**。SYCL compile（只編譯、不執行）：`dit_p6_sycl_runtime.cpp`（p6 / `-DP6DIT_USE_P13B_FP=1` 兩模式）rc 0、`dit_adapter.cpp` rc 0。 |
| **preflight 真 weights plan** | 目標 checkpoint `minimax_h3_ref2va_pruned_int8_convrot.safetensors`（20.97 GB 檔）：**p6 loader 實際 device bytes ≈ 19.53 GiB**（50 blocks I8 weights 18.04 GiB + f32 scales + bf16 norms/f16 adaln；top 0.003 GiB；`adaln_t_table` 32 KB；cond weights 1.49 GiB：patch proj f32/bf16 copies、cond_proj [5376,5120] bf16、token_refiner 2 blocks bf16）＋ p6 workspace（S=11,M=2：4.24 MiB；S=19,M=4：8.03 MiB；S=45：9.37 MiB）＋ p13b scratch `wscratch` 28672×5376 bf16 = **0.287 GiB** ＋ hmat 0.24 MiB ＋ embed cond scratch（S=11 1.84 MiB）＋ p13b forward hbuf/hbuf2（S=11 ~0.9 MiB）≈ **19.83 GiB < 28 GiB** → 可行。實測 VRAM peak **20,943 MiB（20.45 GiB）**（含 driver/overhead），與估算一致。`P6DiTBackend::plan_device_bytes()` 仍是保守常數 21,541,945,344 B（20.06 GiB，Phase 45 的值）。 |
| **gated 真 weights smoke（一次）** | 單 process 單 handle，`timeout --signal=KILL 120`，單一 GPU 工作。`libp13bdit.so`（p6+p13b，icpx -fsycl -O3，`p13b_forward_fp` exact-bf16）＋ `dit_p6_sycl_runtime.cpp`（`-DP6DIT_USE_P13B_FP=1`）＋ `dit_adapter.cpp`（`-O2 -fno-strict-aliasing`）＋ `p46_smoke.cpp`。結果：**rc 0、elapsed 18.3 s、stage/open 14.13 s、forward 4.05 s、video[512] finite=1 maxabs 32.604 rms 7.949、audio[128] finite=1 maxabs 11.71778 rms 2.3574、aout[0..3]=0.371606/0.47835/0.391904/3.40215、out[0..3]=−12.8958/2.46658/−16.6614/1.73702、RoPE cos[528] sin[528] text_cos[144] text_rope_uploaded=1**；VRAM peak 20,943 MiB（after 20,785 MiB）；gate：**engine reset 0→0、Oops 0→0、zombie 0、owner 容器（open-webui healthy 等）healthy、GPU idle（util 0%、228 MiB）** → **GATE PASS**。真走 p13b fp 路徑（不是 CPU ref）：`rt->forward` → `p13b_forward_fp`（vtable fp 模式）。 |
| **事故 / 停止情況** | (a) 首次 smoke 執行 rc=127（動態連結失敗：相對 rpath 找不到 `libp13bdit.so`）→ 未開 GPU、無 reset，修 rpath 後重跑（不算 GPU 事故）。(b) `p13b_last_error` 在 `p13b_dit.cpp` 不存在 → runtime TU 改用 `p6_last_error`（p13b 的錯誤也走 x.last_err）。(c) **icpx 2026.2.1 `-O2` miscompile**：`P6DiTBackend::forward` 的 audio-out 寫入 loop 在 `-O2`（default strict aliasing）被丟掉（aout 全 0）；`-O0`/`-O1`/`-fno-strict-aliasing`/`-fsanitize=undefined` 都給正確值 0.371606…；g++ `-O2` host 測試 266/266 PASS；SYCL smoke build 用 **`-fno-strict-aliasing`** 得正確結果。 (d) 兩次除錯用 print 的 UB（空 vector `out_a[0]` 讀取）→ 已移除。**全程沒有 crash / segfault / timeout / engine reset / OOM / Oops / SSH 無反應**；每次 GPU run 前後 dmesg reset/Oops 0→0。 |
| **B70 狀態** | 開始：uptime 1 day 21:02、GPU idle 228 MiB、owner 容器 healthy、zombie 0。結束（06:37Z / 14:37 CST）：uptime **1 day 21:56（連續、無 reboot）**、GPU idle（util 0%、228 MiB）、owner 容器 healthy（open-webui / artex-gateway / artex-1 / artex-postgres-1 / artex-docker-socket-proxy-1 / juice-shop up 46 h）、zombie 0、dmesg Engine reset **0**、Oops **0**。**沒有停/重啟 owner 容器；沒有改 owner venv / `~/h3-intel` / 系統套件。** |
| **B70 `/tmp/xuan-xpu-p46`** | **保留供核對**（`snap/`＝最終樹、`patches/`、`logs/`、`bins/`、`p6build/`＝libp13bdit.so、`base/`＝Phase 45 狀態用於 dry-run）；報告與 repo 的 `xpu/phase46/`、`samples/p46_p6dit_smoke/` 已同步所有結果；若要清：`rm -rf /tmp/xuan-xpu-p46`（**本階段沒有清**）。`/tmp/xuan-xpu-p40`、`/tmp/xuan-xpu-p41` 沒動。 |
| **交付物** | `XPU_PORT_PHASE46.md`（本檔）、`xpu/phase46/patches/{p46_pipeline_rope_pcm_audio_cond.patch, p46_sycl_runtime_rope_inv_freq.patch, p46_tests_dit_adapter.patch}`、`xpu/phase46/work/`（最終檔：xpu-pipeline/{include,src,tests/sycl_src}、xpu-pipeline-integration/tests）、`samples/p46_p6dit_smoke/{p46_smoke.cpp, p46_run_smoke.sh, p46_rope_host_test.cpp, gen_rope_ref.py, gen_rope_ref2.py, logs/}`。**沒有 commit。** |

---

## 1. Snapshot 與基準

### 1.1 在 B70 上

```bash
mkdir -p /tmp/xuan-xpu-p46/{work,logs,bins,p46}
cp -a /tmp/xuan-xpu-p41/snap /tmp/xuan-xpu-p46/snap
cd /tmp/xuan-xpu-p46/snap
patch -p1 < /tmp/xuan-xpu-p46/p42_pipeline_stages.patch            # rc 0
patch -p1 < /tmp/xuan-xpu-p46/p43_real_adapter_idit.patch          # rc 0
patch -p1 < /tmp/xuan-xpu-p46/p45_pipeline_idit_audio_pcm.patch    # rc 0
patch -p1 < /tmp/xuan-xpu-p46/p45_tests_and_sycl_runtime.patch     # rc 0
# = Phase 45 狀態（p41 snapshot + p42 + p43 + p45 patches）
cp -a xpu-pipeline /tmp/xuan-xpu-p46/work/xpu-pipeline_p45_backup
cp -a xpu-pipeline-integration /tmp/xuan-xpu-p46/work/xpu-pipeline-integration_p45_backup
# 然後在其上做 Phase 46 編輯（patch 見 §7）
```

Phase 45 的 `/tmp/xuan-xpu-p45` 已清；以 p41 snapshot + p42/p43/p45 patches 重建 Phase 45 狀態，四個 patch 全部 clean apply（rc 0）。**p46 patches 對這個 Phase 45 狀態 `--dry-run` 全部 clean（rc 0）**（`logs/dry_p46_*.log`）。

### 1.2 最終檔 md5

| 檔案 | md5 |
|---|---|
| `xpu-pipeline/include/dit_adapter.hpp` | `a4724b0db1ffea22015039095727040c` |
| `xpu-pipeline/include/stage_plan_manager.hpp` | `3471ae875ce634a038fee7c433269ee3` |
| `xpu-pipeline/src/dit_adapter.cpp` | `ac515249c019ccbc44032b2ea3b0fe2d` |
| `xpu-pipeline/src/stage_plan_manager.cpp` | `21606992c6fdf9f26992ba76de378366` |
| `xpu-pipeline/src/xpu_pipeline.cpp` | `fe3b2cea0e67d8b3688b0a98326b1b02` |
| `xpu-pipeline/tests/sycl_src/dit_p6_sycl_runtime.cpp` | `5915a87c43b8c7dbe670d48f7ba3ceba` |
| `xpu-pipeline-integration/tests/test_p43_dit_adapter.cpp` | `96933423a2d5cb91a8888a570bf17a12` |

（`logs/md5_p46_files.txt`；`samples/p46_p6dit_smoke/logs/` 有副本。）

---

## 2. Phase 46 gap 修正

### 2.1 RoPE 表 runtime 填充（gap 1）

**Phase 45 的問題**：`P6DiTBackend::forward` 把 `cosf=nullptr/sinf=nullptr` 傳給 runtime 的 `upload()`、沒有呼叫 `text_rope`；`p6_upload` 的 cos/sin 是零表 → **RoPE 被悄悄關掉**。

**本階段**（`dit_adapter.hpp/.cpp`）：

```cpp
constexpr int32_t kP6RoPEHalf = 16;              // inv_freq [16]
constexpr int32_t kP6RoPEDim = 3 * kP6RoPEHalf;  // cos/sin [S, 48] per row
constexpr int32_t kP6RoPEAxes = 3;
struct P6RoPEPlan { std::vector<double> positions; int32_t rows; std::vector<double> text_positions; int32_t text_rows; };
bool p6_rope_positions(int32_t text_len, int32_t latent_t, int32_t latent_h, int32_t latent_w,
                       int32_t audio_t, P6RoPEPlan* out, std::string* err);
bool p6_rope_positions_segments(const DiTForwardArgs& args, int32_t audio_t, P6RoPEPlan* out, std::string* err);
bool p6_rope_cos_sin(const std::vector<double>& positions, int32_t rows, const float* inv_freq16,
                     std::vector<float>* cosf, std::vector<float>* sinf, std::string* err);
```

- **位置格**（與 `xpu/phase6/p6_layout.py` 逐項對齊；T2VA）：text rows = `(t=arange(text_len), 0, 0)`；audio rows = channel-major stereo：`t = cursor + [0..T_a-1]`、`h=0`、`w` 釘在 frame grid 兩極（`w_low`/`w_high`）；video rows = 2×2 patch frame grid：`t = cursor + cumsum(FRAME_RESCALE*FRAME_PER_TOKEN[k%5])`（`FRAME_PER_TOKEN=(1,4,4,4,4)`、`FRAME_RESCALE=5/3`）、`h/w = axis_from_sqrt_area(latent_h|w, 2, sqrt(h*w))`；**cursor = text_len**（audio 段不推進 cursor，video 用同一 cursor — 與 validated `_video_grid(latent_t, frame, cursor)` 一致）。
- **cos/sin**：`per_axis = pos[:,axis]*inv_freq[j]`、half = concat(3 axes) [48]、cos=cos(half)、sin=sin(half)（float64 運算，float32 表）——與 validated `rope_cos_sin` 相同。
- **cond rows（segments 版）**：CondVideo segment = keyframe-style cond block：`cond_t = text_len + FRAME_RESCALE * sub_index`（`H3SegmentDesc::sub_index`），每 block 一個 frame-block 的 video grid；RefAudio = `_audio_grid(cursor=text_len, T, w_low, w_high)`——與 validated `PackedLayout` 的 keyframe `cond`/`cond_audio` 規則一致。
- **inv_freq 取得**：`P6DiTRuntime` vtable 新增 optional `bool (*rope_inv_freq)(void* user, float* inv_freq16)`；SYCL runtime TU（`dit_p6_sycl_runtime.cpp`）`rt_open()` 開完 checkpoint 後 `read_rope_inv_freq(ckpt, g_state.inv_freq)`（safetensors header → `rope.inv_freq` f32 [16]，pread 不 mmap 21 GB 檔），`Runtime` 的 `rope_inv_freq` 回傳它。`P6DiTBackend::probe()` 與 `stage()` 後會抓 inv_freq；`forward()` 若還沒有會再問 runtime；**沒有 inv_freq → fail-closed**（`"P6DiTBackend: rope.inv_freq not available …"`，不再靜默零表）。host tests 用 `set_rope_inv_freq()` 注入測試表（幾何衰減序列 `1/10000^(i/16)`）。
- **forward 接線**：`text_rope(n_text=text_len, tcos, tsin)` 後 `upload(…, cosf, sinf)`（[S,48]）。`last_rope_cos()/last_rope_sin()/last_text_rope_cos()/…/last_text_rope_uploaded()` 為診斷。
- **對照**：`gen_rope_ref*.py` 用 owner venv 的 torch（**唯讀**）跑 validated `xpu/phase6/p6_layout.py` 產生參考表 → C++ host test 比較（`p46_rope_host_test.cpp`、`rope_check2.cpp`）：三組 geometry 最大絕對誤差 **≤ 6.26e-7**（float32 精度）；text cos/sin ≤ 6e-8。→ **PASS**（`logs/rope_ref_check.txt`）。

### 2.2 device PCM 的 host-visible copy（gap 2）

**Phase 45 的問題**：Stage D device path 的 `AudioLatent::pcm` 是 device USM；HostMux 需要 host-visible PCM。

**本階段**（`stage_plan_manager.hpp/.cpp`、`xpu_pipeline.cpp`）：

- `SyclStageHostBufferAllocator : StageBufferAllocator`：`alloc` = `sycl::malloc_host(n, *q_)`（host-visible pinned USM，queue-bound）、無 queue 時 host `malloc`；`free` = `sycl::free(handle, *q_)` / `free`；`host_visible()==true`。
- `pcm_copy_device_to_host(q, dev, host, samples, err)`（queue overload：`q->memcpy` + `q->wait()`）與 `pcm_copy_device_to_host(dev, host, samples, err)`（host stub / no-queue：memcpy）；null pointer / 0 samples 有定義（0 samples no-op success；null → false + "null PCM pointer"）。
- Stage D (`xpu_pipeline.cpp`)：
  - `!q_`：host vector（Phase 45 行為）；
  - `q_ && im.pcm_allocator`：`pcm_allocator->alloc("stage_d_pcm", 2*T_a*800*4)` → `decode(...)` → **`pcm_copy_device_to_host(q_, pcm_device, pcm_staging, pcm_numel, err)`** → `audio_latent.pcm = pcm_staging.data()`（host-visible）→ mux → `pcm_allocator->free(pcm_device)`（失敗路徑也 free）；
  - `q_` 無 caller allocator：`SyclStageHostBufferAllocator.alloc("stage_d_pcm_host", …)`（host-visible USM；GPU kernel 可直接寫、host 可讀；不需多一次 copy）→ decode → mux → free。
- host tests（`test_p46_pcm_host_visible_copy`）：host-visible allocator（no queue/queue，host readable）、`pcm_copy_device_to_host`（no queue、queue overload、null 拒、0-sample no-op）、pipeline Stage D PCM fill（mux 看到 channels=2、samples=latent_t*800、PCM 值 0.75）。PASS。

### 2.3 audio tail 與 cond rows 接入（gap 3）

`DiTForwardArgs` additive 欄位：`cond_video_numel`、`cond_audio_numel`（`cond_video`/`cond_audio` 已存在）。`P6DiTBackend`：

- **audio tail**：`hidden_numel - video_numel` 必須是 32 的倍數（audio rows）；audio tail 必須 2*T_a（stereo channel-major）；`audio_t`：`args.audio_t` > tail 幾何 > `set_audio_frames()` hint（adapter 的 `configure_audio_geometry` 對應）；tail 與 `args.audio_t` 不一致→拒。audio rows 走 `embed_batch(1)`（`pack_audio` channel-major）、segments tag 2；`forward_fp/forward(h, vid_rows, video_r, aud_rows, audio_r, out_v, out_a, ms)`；out_a → audio velocity out（`[32,2,T_a]`、negate、channel-major 互逆），video 如舊（unpatchify + negate）。audio rows 在 packed x 的 offset = `text_len + cond_total`（`[text|cond|audio|video]`）。
- **cond rows**：caller `H3SegmentDesc` 若含 `CondVideo`/`RefAudio`：`p6_cond_rows_from_segments()` 驗證表是 `[0,S)` 的連續 partition（`start == covered`）、S == text+cond+audio+video、cond 必須直接接在 text 之後、target audio 必須接在 cond 之後；缺 `cond_video`/`cond_audio` → fail closed；`cond_video_numel` 必須 = blocks×video_rows×96（每 CondVideo block 一個 video latent C-major `[24,T,h,w]`，patchify 後 `embed_batch(0)` 寫到 segment start）；`cond_audio_numel` = rows×32（`[32,2,T]`，pack_audio → `embed_batch(1)`）；CondVideo 與 RefAudio segments 可重複/交錯（依 segment 順序寫入 start offsets）。`p6_make_mod_table`：CondVideo label `max(t_v,0.999)`（tag 0）、RefAudio label `max(t_a,1.0)`（tag 2）——修了 phase 45 的 RefAudio inner condition bug；M = unique labels 數（cond 存在時可為 4，workspace sizing 用）。RoPE 位置用 `p6_rope_positions_segments`。
- `describe_layout(args, LayoutInfo*)`（additive，不碰 device）：`seq_len`、`video_rows`、`audio_rows`、`cond_video_rows`、`cond_audio_rows`、`text_rows`、`M`、`n_segments`。
- host tests：`test_p46_rope_tables_uploaded`（S=11/M=2、cos/sin 非 null、text_rope 1 次、cos row0=1、sin row0=0、cos row1=cos(1×inv[0])、audio row3 t=3、audio row3 w=0 axis-2 cos=1、tables finite；缺 inv_freq fail-closed、無 upload）、`test_p46_describe_layout_and_audio_tail`（rows 4/4/3、S=11、M=2、3 segments；embed kinds 0/1/2；forward video 4 + audio 4；audio out=−audio rows；audio row 起點=text_len；video 起點=text_len+audio_rows；audio_t 不一致拒；奇數 audio tail 拒）、`test_p46_cond_rows_layout`（CondVideo+RefAudio：S=19、M=4、5 embeds、triples 3..7 tag 0 / 6..7 rows 7..11 tag 2、tvals 含 0.999 與 1.0、缺 cond_video 拒、segments 未覆蓋 S 拒）、`test_p46_pcm_host_visible_copy`。

### 2.4 沒改的東西

- **沒有改 DiT 數學/參數**：`p6_dit.cpp`、`p13b_dit.cpp`、`p5_dit_run.cpp` 等 validated 來源原封不動（p46 只編譯它們成 libp13bdit.so）。
- `P6DiTBackend::plan_device_bytes()` 仍是 phase 45 的保守 20.06 GiB 常數（真量測見 §3；phase 47 可改成 runtime plan 回呼）。
- 其他 Phase 45 遺留：`reuse_kv` / `two_pass` / Stage C / B2 仍未做；real-modules 注入路徑仍注入 HostDiT（caller 自行 set RealDiTAdapter+P6DiTBackend）；`xpu-pipeline/CMakeLists.txt` 未把 `xpu-p6dit-sycl` 當 target（runtime TU 在 `xpu/phase46/work/xpu-pipeline/tests/sycl_src/dit_p6_sycl_runtime.cpp`，手動 icpx 編譯，見 §4）。

---

## 3. Preflight 真 weights plan / VRAM

### 3.1 對象與真 weights bytes

| 項目 | 值 |
|---|---|
| checkpoint | `/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors`（20,970,379,616 B；932 tensors；有 `rope.inv_freq` F32 [16]） |
| p6 loader 實際 device bytes（算自 safetensors header） | 50 blocks：I8 weights 18.04 GiB + f32 `weight_scale`（rows）+ bf16 norms + f16 adaln；top layer 0.003 GiB；`adaln_t_table` 32 KB；cond weights（patch proj f32 + bf16-rounded copies、`condition_proj` [5376,5120] bf16、token_refiner 2 blocks bf16）1.49 GiB → **≈ 19.53 GiB** |
| p6 activation workspace（S,M） | S=11,M=2: 4.24 MiB；S=19,M=4: 8.03 MiB；S=45: 9.37 MiB |
| p13b scratch（fp path） | `wscratch` 28672×5376 bf16 = 0.287 GiB；hmat 256×256 f32 0.24 MiB；`lbuf` 小；forward hbuf/hbuf2（S=11 ~0.9 MiB） |
| embed cond scratch | S=11: 1.84 MiB |
| **估算總計** | **≈ 19.83 GiB < 28 GiB** → 可行（不超 budget） |
| 實測（smoke）VRAM peak | **20,943 MiB（20.45 GiB）**；after 20,785 MiB（含 driver/其他 overhead） |

結論：plan < 28 GiB，安全載入；採 minimal latent geometry `text_len=3, latent_t=1, latent_h=4, latent_w=4, audio_t=2` → **S=11、M=2、video rows 4×96、audio rows 4×32**（與 Phase 45 §6.3 建議的 S=11/M=2 相同）。

### 3.2 真實 weights 的 gated smoke 做法

- **libp13bdit.so**：`p6_build` 式 staging（`xpu/src` 的 p5 來源 + `xpu/phase6/p6_dit.cpp` + `xpu/phase13/p13b_dit.cpp`）→ `icpx -fsycl -O3 -std=c++20 -fPIC -shared src/p13b_dit.cpp -o build/libp13bdit.so -ldnnl`；`/tmp/xuan-xpu-p46/p6build/build/libp13bdit.so`（1.67 MB）。符號：`p6_open/p6_last_error/p6_reset/p6_upload/p6_embed_batch/p6_text_rope/p6_forward/p6_close`、`p13b_open/p13b_forward_fp/p13b_close/p13b_layer_pre/post/p13b_get_x/p13b_final_only/...`。
- **runtime TU**：`dit_p6_sycl_runtime.cpp` 用 `-DP6DIT_USE_P13B_FP=1` 編（`p6dit_runtime()` → `p13b_open`/`p13b_forward_fp`，`rope_inv_freq` → 讀 checkpoint）。
- **smoke**：`samples/p46_p6dit_smoke/p46_smoke.cpp`（`P6DiTBackend b; b.probe(ckpt); b.stage(); b.forward(minimal); b.release()`）。
- **runner**：`samples/p46_p6dit_smoke/p46_run_smoke.sh`：preflight（uptime、`dmesg | grep -c 'Engine reset'`、`grep -ci Oops`、`ps -eo stat | grep -c '^Z'`、`docker ps` 容器狀態、xpu-smi）→ `timeout --signal=KILL 120 <binary> <ckpt> fp` → postflight 同 → gate（rc 必須 0，reset/Oops 必須不變）→ 違反回 rc 99。

### 3.3 gated smoke 結果（`samples/p46_p6dit_smoke/logs/smoke_fp_runner.txt`、`smoke_fp_run_vram.txt`、`vram_used_poll.txt`）

```
-- preflight: 06:33:04Z, uptime 1 day 21:52, engine resets 0, Oops 0, zombies 0,
   containers: open-webui/artex-* healthy (up 46 h), xpu-smi GPU util 0%
[smoke] runtime available=1
[smoke] probe ok (plan_device_bytes=21541945344, 20.06 GiB)
[smoke] stage/open ok in 14125.7 ms (rope_inv_freq_ok=1)
[smoke] forward ok in 4049.9 ms: video[512] finite=1 maxabs=3.2604e+01 rms=7.9490e+00;
        audio[128] finite=1 maxabs=1.1718e+01 rms=2.3574e+00
[smoke] aout[0..3]=0.371606 0.47835 0.391904 3.40215 out[0..3]=-12.8958 2.46658 -16.6614 1.73702
[smoke] rope tables: cos[528] sin[528] text_cos[144] text_rope_uploaded=1
[smoke] done (rc 0)
-- postflight: 06:33:22Z, uptime 1 day 21:53, engine resets 0, Oops 0, zombies 0,
   containers healthy, GPU util 0%
== gate: resets 0 -> 0, Oops 0 -> 0, rc=0 ==  GATE: PASS
```

- **形態**：真走 p13b fp path（`rt->forward` → `p13b_forward_fp`，exact-bf16 gold operator）；不是 CPU ref（沒有 CpuReferenceDiTBackend）。
- **RoPE**：cos/sin [S=11,48]=528、text [3,48]=144 上傳；`rope_inv_freq_ok=1`（runtime 從 checkpoint header 讀到 inv_freq）。
- **timing**：open/weights 14.13 s（含 19.5 GiB H2D + p6_open 內的 p13b scratch/hmat 配置）；steady-state forward 4.05 s；總 elapsed 18.3 s（含 probe/release/exit）。除 gate run 外的多次除錯/驗證重跑（每趟 timeout 120 s + 前後 gate）：open 14.06–14.26 s、forward 3.85–6.12 s（-O0 build 6.1 s、-O1/-O2 ~4.0 s，在 noise 範圍）。
- **VRAM**：poll（0.3 s 間隔，`xpu-smi stats` `GPU Memory Used (MiB)`）：690 → … → **20,943** MiB peak → 20,785 MiB 穩定；after（release/exit 後）228 MiB idle。**< 28 GiB**。
- **穩定性**：該次（含之後的 vram poll run）前後 dmesg Engine reset **0→0**、Oops **0→0**、zombie 0、容器 healthy、uptime 連續（無 reboot）。**整個 Phase 46 期間 dmesg Engine reset 全程 0→0**（沒有 reset 增長）。
- **沒有跑**：full pipeline、大 shape、真長影片、owner TE/VAE gold、其他大模型、S>11 的真 weights；`p6`（dense int8）路徑沒有跑實 weights（只跑了 fp）。

### 3.4 已知限制 / 注意

- **icpx 2026.2.1 `-O2` miscompile**：`P6DiTBackend::forward` 的 audio-out 寫入 loop（negate + channel-major unpack）在 `-O2`（strict aliasing default）的 icpx 編譯下**寫入遺失**（aout 全 0）；`-O0`、`-O1`、`-O2 -fno-strict-aliasing`、`-O2 -fsanitize=undefined`、g++ `-O2`（host 測試 266/266）都給正確值。**SYCL smoke build 使用 `-fno-strict-aliasing`**；這是 compiler/aliasing 邊界（seam 以 raw pointer 傳遞 host/device 緩衝，屬 C-style 別名密集碼）。Phase 47 應在 SYCL build flags 固定 `-fno-strict-aliasing`（或找出確切 UB 點）。
- **`p13b_last_error` 不存在**：Phase 45 的 runtime TU 宣告了 `p13b_last_error` 但 `p13b_dit.cpp` 沒有該符號（錯誤經 `p6_last_error` / `x.last_err`）。Phase 46 已把 runtime TU 的 fp 模式改用 `p6_last_error`；`-DP6DIT_USE_P13B_FP=1` 編譯/連結 OK。
- **`plan_device_bytes` 仍是常數**（20.06 GiB）不是真量測（真量測≈19.53 GiB weights + scratch）；Phase 47 可加 runtime 的 plan callback。
- **cond rows** 是 interface + host/fake-runtime 測試驗證的；**沒有在真 weights 上跑 cond rows**（Ref2VA/FL2VA 待 phase 47）。RoPE 的 cond positions 以 `sub_index` 的 keyframe 慣例實作（文件列明）。
- **audio tail** 在真 weights 上已跑（S=11 含 4 個 audio rows；audio out 非零且 finite）。
- **p6 (dense int8) 路徑** 沒有真 weights 跑（只跑 fp）；p6 路徑的 `forward`（非 fp）在本階段的 host fake 測試有覆蓋（audio tail / cond rows 的 embed/segments）。
- **`B70 /tmp/xuan-xpu-p46` 保留**（供核對）；沒有清。

---

## 4. 驗證記錄（B70，CPU-only + 1 次 gated GPU smoke）

| 檢查 | 指令 | 結果 |
|---|---|---|
| host configure | `cmake -S . -B build_host46 -DXPU_BUILD_SYCL=OFF -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON -DXPU_VAE_USE_ONEDNN=OFF`（source oneAPI setvars） | **rc 0** |
| host build | `make -C build_host46 -k -j16` | **rc 0**（0 errors） |
| host ctest | `ctest --test-dir build_host46 --output-on-failure` | **23/23 passed**（含 `xpu_p43_dit_adapter_test` 266 assertions） |
| real-modules configure/build/ctest | `-DXPU_PIPELINE_USE_REAL_MODULES=ON` → build → ctest | rc 0 / rc 0 / **24/24 passed**（含 `xpu_p43_real_adapters_test` 25 assertions） |
| TE host tests | `cd xpu-qwen3vl-encoder && OUT=… bash tests/run_tests.sh` | **ALL HOST TESTS PASS（5/5）** |
| g++ -O2 host | `-DCMAKE_CXX_FLAGS=-O2` build → adapter test | **266/266 passed**（0 failed） |
| SYCL compile（只編譯） | `icpx -fsycl -O2 -std=c++20 -fPIC -c dit_p6_sycl_runtime.cpp`（p6 / `-DP6DIT_USE_P13B_FP=1`） | **rc 0 / rc 0** |
| SYCL compile dit_adapter | `icpx -fsycl -O2 -std=c++17 -fPIC -c dit_adapter.cpp` | **rc 0** |
| RoPE reference | `p46_rope_host_test` + `rope_check2`（vs `p6_layout.py`，owner venv torch） | **PASS**（maxabs ≤ 6.26e-7） |
| patch dry-run | 對 Phase 45 狀態（`/tmp/xuan-xpu-p46/base/snap`）`patch -p1 --dry-run` ×3 | 全部 clean（rc 0） |
| smoke build | `icpx -fsycl -O2 -fno-strict-aliasing … p46_smoke.cpp dit_adapter.cpp dit_p6_sycl_runtime.cpp libp13bdit.so` | **rc 0** |
| **gated 真 weights smoke** | `bash p46_run_smoke.sh fp 120`（preflight → timeout 120 → postflight → gate） | **GATE PASS**（rc 0、reset 0→0、Oops 0→0、zombie 0、containers healthy；open 14.13 s、forward 4.05 s、video/audio finite、VRAM peak 20,943 MiB） |
| B70 狀態（開始 / 結束） | uptime 1 day 21:02 → **1 day 21:56（連續、無 reboot）**；GPU idle 228 MiB；owner 容器 healthy；zombie 0；dmesg Engine reset 0、Oops 0 | 同上 |

**沒有執行**：full pipeline、大 shape、真長影片、owner TE/VAE gold、其他大模型、owner venv 寫入、容器重啟。

---

## 5. 事故 / 停止情況

1. **首次 smoke rc=127（非 GPU 事故）**：`p46_smoke_fp` 第一次執行時動態連結失敗（連結時用相對 rpath `p6build/build/libp13bdit.so`，從其他 cwd 跑找不到）。失敗發生在 `main` 前的動態載入 → **沒有開 GPU、沒有 reset**；改絕對 rpath 後重跑成功（第一趟 120 秒的 timeout 實際 0.001 s 就結束，pre/post dmesg 0→0）。
2. **`p13b_last_error` 符號不存在**（Phase 45 runtime TU 的假設）：連結 smoke 時 undefined reference；已修 runtime TU 用 `p6_last_error`（p13b 的錯誤走 `x.last_err`）。
3. **icpx -O2 miscompile**（§3.4）：debug 過程中多次以 `timeout` 重跑，**沒有 crash/reset**；每趟前後 dmesg 0→0。用 `-fno-strict-aliasing` 得正確結果。
4. **兩次 debug print 的 UB**（`out_a[0]` 在 audio_r=0 時讀空 vector）→ ASan 定位、已移除；之後乾淨 build 通過。
5. **沒有** crash / segfault / timeout / engine reset / OOM / Oops / SSH 無反應 / zombie；**沒有** 連續盲試（每次 GPU run 都 timeout + gate + 前後檢查；失敗先靜態分析）。

---

## 6. 剩餘 Phase 47（建議）

1. **Standalone pipeline 小 T2VA/Ref2VA sample**：`xpu-pipeline` `bind_queue` + S 最小（steps=1、cfg=1）+ Stage B1 `RealDiTAdapter(&P6DiTBackend)` 真 `libp13bdit.so`/`libp6dit.so` → Stage D（audio VAE decode 有 real adapter；**video VAE decoder adapter 尚缺**）→ mux。PCM host-visible copy 已補（§2.2）。
2. **TE / VAE adapters 全接**：real-modules 注入仍是 HostDiT stub；`xpu-pipeline/CMakeLists.txt` 要把 p6/p13b SYCL target（`xpu-p6dit-sycl`）連進 pipeline；`real-modules` 注入改 `RealDiTAdapter(&P6DiTBackend)`。
3. **S=7/16/30（或 minimal S）真 weights parity**：對 gold（Phase 36/39 gold）relL2 與 Phase 39/44 的 5.9e-4 比較；`p6` dense path 真 weights。
4. **cond rows 真 weights**（Ref2VA/FL2VA）：`cond_video`/`cond_audio` latent 路徑、RoPE cond positions、segments；`sub_index` 的 keyframe 慣例要對齊 owner 的 resolved_frame_index 語意。
5. **plan 量測**：`P6DiTBackend::plan_device_bytes()` 由 runtime 回 plan callback（weights bytes + workspace（S,M）+ p13b scratch），取代保守常數；與實測 20,943 MiB 對照。
6. **owner independent E2E**；`reuse_kv` / `two_pass` / Stage C / B2；**SYCL build flags 固定 `-fno-strict-aliasing`**（或找 UB 點）；`xpu/phase46` 的 cond/fake 測試可延伸到 `RealDiTAdapter::forward_step_cfg_audio` 的 cond 場景（audio CFG 已有）。
7. 清 `/tmp/xuan-xpu-p46`（本階段保留供核對）。

---

## 7. 交付物 / repo 佈局

- `XPU_PORT_PHASE46.md`（本檔）
- `xpu/phase46/patches/`（對 Phase 45 狀態 `-p1` clean；dry-run 通過）：
  - `p46_pipeline_rope_pcm_audio_cond.patch`（5 files：`xpu-pipeline/include/{dit_adapter.hpp, stage_plan_manager.hpp}`、`src/{dit_adapter.cpp, stage_plan_manager.cpp, xpu_pipeline.cpp}`）
  - `p46_sycl_runtime_rope_inv_freq.patch`（`xpu-pipeline/tests/sycl_src/dit_p6_sycl_runtime.cpp`）
  - `p46_tests_dit_adapter.patch`（`xpu-pipeline-integration/tests/test_p43_dit_adapter.cpp`：+Phase 46 tests）
- `xpu/phase46/work/`：最終檔（xpu-pipeline/{include,src,tests/sycl_src}、xpu-pipeline-integration/tests/test_p43_dit_adapter.cpp）
- `samples/p46_p6dit_smoke/`：
  - `p46_smoke.cpp`（gated smoke harness）、`p46_run_smoke.sh`（runner + gate）、`p46_rope_host_test.cpp`、`gen_rope_ref.py`、`gen_rope_ref2.py`
  - `logs/`：`smoke_fp_runner.txt`（完整 pre/post/gate）、`smoke_fp_run.txt`、`smoke_fp_run_vram.txt`、`smoke_fp_pre/post.txt`、`vram_used_poll.txt`、`vram_poll.txt`、`ctest_host46.txt`、`ctest_real46.txt`、`te_run_tests46.txt`、`p43_dit_adapter_test46.txt`、`p43_real_adapters_test46.txt`、`build_*46.txt`、`configure_*46.txt`、`sycl_compile_*.txt`、`rope_ref_check.txt`、`results46.json`、`md5_p46_files.txt`、`dry_p46_*.log`、`patch_p4*.log`、`build_smoke_fp*.txt` 等
  - `results/`：目前空（結果以 logs/results46.json 呈現）；無
- **沒有 commit**；**沒有動 bot-2**；沒有動 phase 1–45 舊檔（只新增 `xpu/phase46/`、`XPU_PORT_PHASE46.md`、`samples/p46_p6dit_smoke/`）。
- B70 `/tmp/xuan-xpu-p46` **保留**（snap、patches、logs、bins、p6build、base）；`/tmp/xuan-xpu-p40`、`/tmp/xuan-xpu-p41` 沒動。

---

## 8. 結論 / 下一步

- Phase 45 列的三個 gaps（RoPE runtime fill、device PCM host-visible copy、audio tail / cond rows 接入）都已在 host 層完成並有測試覆蓋；RoPE 表與 validated `p6_layout.py` 逐值對齊（≤ 6e-7）；缺 `rope.inv_freq` 時 fail-closed；PCM host-visible 路徑在 host stub 與 queue 路徑都有定義。
- 真 weights 最小 shape gated smoke **通過**：p13b fp 路徑、minimal S=11/M=2、open 14.1 s、forward 4.05 s、video/audio 輸出 finite 且非零、VRAM peak 20,943 MiB（估算 19.83 GiB）、reset 0→0 / Oops 0→0 / zombie 0 / 容器 healthy；**全程沒有 crash/reset**。
- 工具/實作問題已記錄並解決：`p13b_last_error` 缺失（runtime TU 改用 `p6_last_error`）；icpx 2026.2.1 `-O2` strict-aliasing miscompile 以 `-fno-strict-aliasing` 解決（SYCL build 應固定此 flag 或找 UB）。
- **Phase 47 第一件事**：把 `RealDiTAdapter(&P6DiTBackend)` 接進 standalone pipeline（Stage B1）＋ Stage D audio/video VAE adapters + mux 的最小 T2VA sample；然後 cond rows 的真 weights Ref2VA/FL2VA、真 weights parity（S 小 shape）與 plan 量測。
