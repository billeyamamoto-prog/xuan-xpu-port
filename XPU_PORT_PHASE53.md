# XPU 第五十三階段：整合 NIMNIM cross-review 修正、真正 compile/host tests 與 checkpoint schema 驗證（Phase 53，item 171）

日期：2026-12-25（CST；UTC 2026-12-24 20:xx）· 工作樹：`xuan-xpu-port`（未 commit）· B70 `/tmp/xuan-xpu-p53`（**保留供核對**，報告講明）· 未改 bot-2 / NIMNIM 原檔（全部拷貝到 `/tmp/xuan-xpu-p53`）· 未改 owner venv / `~/h3-intel` / 系統套件 / 模型檔（probe 全程唯讀 mmap header）· 未停 / 重啟 owner 容器 · B70 保持開機、GPU idle 228 MiB、0 zombie、owner 容器 healthy 3、dmesg Engine reset 1（baseline 1）/ Oops 0 / OOM-kill 2（baseline 2）。

**本階段一句話**：把 NIMNIM `wjr-pending-crossreview-impl1.tar.gz`（7 個模組 patch、fixed trees、IMPLEMENTATION-NOTES.md、B1–B12）解到 `/tmp/xuan-xpu-p53` 對 bot-2 模組副本套用：6 個 patch 乾淨套用、**xpu-stage-c-upscale 的 patch 對 bot-2 噹前的檔不能套（conflict；bot-2 嘅 tree 已經係「partially fixed」版本）**；用 B70 g++ 13.3 逐個 host compile + 真正跑 host tests —— **絕大部分 fixed tree 仍然 compile 唔到（NIMNIM 講明 UNCOMPILED）——本階段共修好 30+ 個真實 compile/API/邏輯錯誤**（包括 stage-c parser 兩個令 0 個 tensor 被讀到嘅 bug、StageCResidency 缺失、ckpt-loader `get_num` 誤回 bool、`Hadamard256::init` 維度 bug 致 ASAN heap-buffer-overflow、fp16 subnormal decode、dit-lora 多個 namespace/overload 錯誤、perf-opt `std::expf`/`get_linear_id`/雙 `main()`、stage-e brace 缺失/成員名衝突、`sycl::event` 唔可以 if 等等），之後 **dit-lora 11/11、model-compat 8/8、stage-c 32/0、stage-e 32/0 全過；vae-perf-opt 54 pass/5 fail（fp32 default/fast-path、conv1d out length、rvq codebook 佈局 → test expectation 爭議）；xpu-h3-ckpt-loader 141 checks 5 failed（全部係 test message-substring 同實現 message 唔夾；fail-closed 行為正確）**；icpx -fsycl 只 syntax check（唔碰 GPU）：**vae-perf-opt、stage-c、stage-e、video-vae-encode/onednn_conv3d 通過 icpx 編譯；av-vd 仲有 15 個 icpx error、video-vae-encode 其餘 TU 仲有 21 個 error**（兩個模組之前從未 compile 過）。在 B70 對 31 個真實 safetensors **唯讀 probe**：`minimax_h3_ref2va/fl2va_pruned_int8_convrot`（兩個 validated）→ **ADAPTER_LOSSLESS**（200 lossless-adapter，唔係 NIMNIM NOTES 預期嘅 VALIDATED，因為真檔有 `comfy_quant` marker（`{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}`）同 `weight_scale [N,1]` → classifier 要 flatten；**但 p6 讀 numel 已經可以直讀**）；rowwise/dasiwa → ADAPTER_LOSSLESS；HQ/hybrid → UNSUPPORTED（`adaln_t_table dtype BF16 (expected F32)`、`rope.inv_freq dtype BF16/F16`、20 bf16-island）；FastH3 → UNSUPPORTED（to_gate_compress/VSA、42-of-50 block census 缺 18 個、[4097,16] rank-16）；NVFP4-AWQ/fp8 TE、video VAE（fp16/int8_convrot/detail-X2）、latent upscaler、audio VAE、qwen_image 等 → UNSUPPORTED（component 唔係 DiT 或 namespace 唔識別）。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **B70 工作目錄** | `/tmp/xuan-xpu-p53`（**保留**：`nimnim_fix/` 唯讀參考解開、`modules/` bot-2 原樣副本、`fixed_xpu-*`（impl1 patch 套用後 + 本階段修正）、`patch_out/`（p53_fixes_*.patch）、`logs_final/`、`probe_results.txt`、`p50_gate/`（phase51-integration.patch + schema gate 套用後的 p50 copy）、`stubinc2/`（host-only SYCL shim，見 §2.4））。未動 bot-2 / NIMNIM 原檔。 |
| **NIMNIM impl1 套用** | tarball 解到 `nimnim_fix/wjr-pending-crossreview/{FINDINGS,IMPLEMENTATION-NOTES,README}.md + patches/*.patch + fixed/*`。**6/7 modules：`git apply --check` rc=0 且套完 == fixed/ 對應檔案（xpu-av-vd、xpu-dit-lora、xpu-model-compat、xpu-vae-perf-opt、xpu-video-vae-encode、xpu-stage-e-detailx2）**；**xpu-stage-c-upscale：bot-2 檔同 patch 的一套 base 唔同（bot-2 已经係「partially fixed」，test 檔大改）→ `git apply --check` FAIL（patch failed: tests/test_stage_c_upscale.cpp）**；改用 NIMNIM `fixed/xpu-stage-c-upscale` 整棵（== 本階段 base，之後我再修）。**stage-e 特例**：bot-2 的 `xpu-stage-e-detailx2` **比 impl1 fixed tree 新 / 大**（src 658 行 vs 272 行、測試 220 vs 104 行；有 `EnhanceConfig`/`plan_tiles`/`launch_detail_*` 等新 API）→ 保留 bot-2 tree 為 base（`fixed_xpu-stage-e-detailx2`）；impl1 的 older fixed 保留作 `stage-e_fixed_6600B/` 對照；impl1 的 stage-e patch 只改 CMake genex（本就已等於 bot-2 的 genex），所以唔衝突。 |
| **模組 origin 與 patch 順序** | 1) `modules/<m>` = bot-2 原樣拷貝；2) 對 6 模組 `git apply -p1 nimnim_fix/.../patches/<m>.patch`（全部 rc=0；套完 diff == fixed tree）；stage-c 用 fixed tree 整棵；3) 本階段修正 = `xpu/phase53/patches/p53_fixes_*.patch`（7 個，對 `modules/<m>` → `fixed_xpu-<m>` 的完整 unified diff；ckpt-loader 是對 pristine tarball 的 diff）。每個 patch 行數：av-vd 87k、stage-c 134k、stage-e 85k、vae-perf-opt 30k、model-compat 25k、video-vae-encode 21k、dit-lora 12k、ckpt-loader 18k。 |
| **真正 host compile + tests** | g++ 13.3.0、cmake 3.28.3、ninja（B70，oneAPI 2026.2.1 env）。**起初 6/7 模組 compile 唔過**（同 NIMNIM 講的一樣，佢冇 compiler）：dit-lora 31 errors（dtype_code/dtype_size 宣告順序、LSafetensorsView 沒有 default ctor、`fail` 唔在多數 member 的 scope、helper 重複定義在 anon-namespace 致 ambiguous overload、`vec.assign(uint8_t*)`→`vector<Bf16>`、const_cast from `const void* const`）；stage-c HEADER 缺 `}  // namespace xpu_stage_c_upscale`（所以後面 #include <algorithm> 被解析咗入 namespace！）、`using namespace sycl;` 在 namespace scope 污染 std::min/max、`SafetensorsView` 冇 default ctor、`sycl::event` 唔可用 if、兩個 parser bug（見 §2.2）令 0 tensor 被讀到、StageCResidency/stage_c_residency/stage_c_module_name/estimate_weights_bytes 缺失（test 要求）；stage-e 成員/accessor 名衝突（`detail_channels` 既係 function 又係 member）、brace 缺失、`INFINITY` 缺 `<cmath>`、`plan_tiles` 係 private 但 test call；ckpt-loader header 有三個 forward/順序問題（`json_parse` 在下面定義）、`verdict_name`/`component_name` 唔係 inline（link multiple definition）、`get_num` 回 bool（`convrot_groupsize` 讀成 1）、`Hadamard256::init()` 同 test 的 Kronecker 迴圈 `n = 4 << step`（應為 4,16,64）令 `h` 只有 64x64 而 memcmp 256x256 → ASAN heap-buffer-overflow、`test_h3_ckpt_schema.cpp` 冇 `tensor()` helper、`f32_to_bf16`/E5M2 測試常數（0x78→應 0x3C）、fp16 subnormal decode（f16_to_f32 將 subnormal 當 0）；model-compat `fp8 e4m3` test 4 仍用舊 convention 0.10546875（應 1.375）；perf-opt `std::expf`×3、`get_linear_id()` on nd_item（icpx error）、`float* qout = quant_out`（`__hip_bfloat16*`）、雙 `int main()`、test `__hip_bfloat16(unsigned)` ambiguous、`*reinterpret_cast<sycl::queue*>(nullptr)`、`std::sqrtf`、conv3d_bf16 呼叫少一個 output 參數；test `fast_path_enabled` 期望 FP32 default 但 header default 係 BF16。**細節+行號見 §3。** |
| **真實 test 結果（B70）** | **xpu-dit-lora 11 run / 11 passed / 0 failed（RESULT: ALL PASSED）**；**xpu-model-compat 8/8/0（ALL PASSED）**；**xpu-stage-c-upscale passed=32 failed=0**；**xpu-stage-e-detailx2 passed=32 failed=0**；**xpu-vae-perf-opt passed=54 failed=5**（5 個均為 test expectation vs 實作/header 爭議：`FP32 => fast path disabled`（header default BF16）、`conv1d out length 2`（L=3,Kw=1 → 應 3）、`rvq q1 -> k=1` / `rvq out[2]=3` / `out[3]=4`（codebook 佈局：實作係 per-quantizer [Q,Qsize,dim]，test 期望 shared））；**xpu-h3-ckpt-loader 141 checks / 5 failed**（全部 test message-substring 期望唔夾：JSON 錯誤文「expected」vs「bad number」、offsets「beyond the data region」vs「byte count … != numel x sizeof」、非 JSON「JSON」vs「implausible header length」，同 i8fast-w8a8-norot 判定（test marker `convrot:true, per_row:false` 期望 ADAPTER_REQUANT，實作判 VALIDATED；marker 語義爭議））。**xpu-av-vd / xpu-video-vae-encode 無 host test（沒有 host-only TU）；有 20+ icpx errors（見下）。** |
| **icpx -fsycl syntax check（唔跑 GPU）** | oneAPI 2026.2.1、icpx 2026.2.1.20261118、dnnl 2026.1。**cube：** `xpu-vae-perf-opt` rc=0；`xpu-stage-c-upscale` rc=0（先修 event 唔可 if）；`xpu-stage-e-detailx2` rc=0；`xpu-video-vae-encode/src/onednn_conv3d.cpp` rc=0（先修 `sycl_kernels::Conv3dSpec` 深 namespace、`dnnl_sycl.hpp` include、`make_stream(eng, q)` 係 reference 唔係 pointer；（std::expf→std::exp））。**fail：** `xpu-av-vd` 15 個 error（`__hip_bfloat16` 原本定義喺 `xpu_av_vd::kernels` 而 av_vd_xpu.cpp in `xpu_av_vd` 見唔到，已搬到 global；仲有 `for_each_1d` 未限定、`SafetensorsView` 唔可 default-construct、`AudioConvT1dView::dilation` 缺、`decode_chunk_optimized` 已 out-of-line 定義冇 declaration、`ws` 呼叫配唔到、`AudioDecodeWorkspaceBounds` 唔係 member、`audio_decode_workspace_bounds` 回 type 唔符 …）；`xpu-video-vae-encode` 其餘 TU 21 個 error（`std::bit_cast`（C++17）、`static_cast<char*>` from `const float*`、`VideoVaeEncoderXpu(VideoVaeEncoderXpu&&)` 冇 declaration、`s.starts_with`、`malloc_device`/`free` 唔配、`std::vector<signed char>::memcpy`、…）。**icpx 唔掂 GPU；唔動 owner 任何嘢。** |
| **critical findings 修復證明（靜態）** | 98,304 WI 截斷：`launch_capped_1d` 在 vae-perf-opt 出現 14 次、原本 `min(total,kMaxWorkItems)` 單次 submit 的地方都改為 chunk loop（`for_each_1d`/`launch_capped_1d`）；attention_outproj K/V row：fixed 代碼 `k_base = qkv + dim + h*hdim`、`k_base[t*3*dim + d]`（唔再 anchor 在 row s）；host-deref device pointer：av-vd 的 patchify/register-token 改成 device kernel（`launch_patchify_mean`、`launch_append_registers_*`、uniform `launch_qkv_bidir_attn_uniform`、`cu_seqlens` host build + q.memcpy）；E4M3：`fp8e4m3_to_f32` exp=(bits>>3)&0xF、man=bits&7、bias 7、NaN 只有 0x7F、0x7E=448、0x3b=1.375（OCP）—— 對應 test 全 PASS；pinned refill race：stage-c `have_ev`/`prev_ev.wait()` + video-vae-encode `have_ev` 定 flag（**`if (prev_ev)` 在 real SYCL 唔 compile，已改 flag**）；`__hip_bfloat16`：vae-perf-opt header 有 struct+`static_assert(sizeof==2)`，av-vd 由 kernels namespace 搬到 global，video-vae-encode 在 sycl_compat.hpp 有。**仲有：`bf16_add_1d` 4-byte memcpy、convT1d bias seed、bf16 infinite→NaN、subnormal、`isnan(v)` 等喺 fixed tree 已修。** |
| **checkpoint schema probe（唯讀）** | 用修好的 `h3_ckpt_convert --probe-only`（唯讀 mmap header；31 個真實 files，唔讀 weights）；`/tmp/xuan-xpu-p53/probe_results.txt`（320 行）⇒ `samples/p53_integration/probe_results.txt`。**結果表見 §5**。**重要 discrepancy：兩個 validated `minimax_h3_*_pruned_int8_convrot` 被 classifier 判 ADAPTER_LOSSLESS 唔係 VALIDATED**（真檔有 200 個 `comfy_quant` marker `{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}` 同 `weight_scale [N,1]` → classifier 要 flatten；NIMNIM NOTES §7-gate 寫「no markers → shape-based → VALIDATED」係錯的；**p6 讀 numel 可以直讀，所以實務仍係 DIRECTLY READABLE**）。FastH3 `fastvideo_fasth3_8step_v2_pruned_int8_convrot` → UNSUPPORTED（to_gate_compress/VSA、census 缺 18/50 blocks、highest index 31、8-step schedule）。HQ/hybrid → UNSUPPORTED（adaln_t_table BF16、rope.inv_freq BF16/F16、20 bf16-island）。**所有 VAE / TE / upscaler / audio VAE / qwen_image 等 → UNSUPPORTED**（component 唔係 DiT；TE 固定 message：standalone TE 只支援 int8 ConvRot qwen3vl；video VAE 固定 message：只支援 int8 ConvRot decoder，fp16/detail-X2 係 Phase 2）。 |
| **phase51-integration.patch / schema gate patch** | **(a) schema gate**：`p50_h3_ckpt_schema_gate.patch` 套在 `/tmp/xuan-xpu-p53/p50_gate/xpu-pipeline`（p50 copy）→ `git apply` 乾淨 rc=0；同步咗我修好的 `h3_ckpt_schema.hpp`；`g++ -std=c++20 -fsyntax-only -I xpu-pipeline/include -I xpu-pipeline/src xpu-pipeline/src/dit_adapter.cpp` rc=0（只剩語法檢查，唔 link 整套 xpu_pipeline；host 全套 build 未做，時間有限）。(b) `phase51-integration.patch`（bot-2；15k）係對 Phase 51 tree（`phase51/work` 係空==冇 xpu_pipeline.*），**目標檔 `xpu/phase51/work/xpu_pipeline.{hpp,cpp}` 在 repo 內係空目錄**；`xpu/phase49/work/xpu_pipeline.cpp` 有 p49 版；本階段只做 **patch 閱讀 + 冇 hack 到 validated p51（唔改 Phase 51 validated pipeline 行為）**；原檔 "not applied"——記錄為 blocker（需 p51 tree 真實來源）。 |
| **B70 健康 / 事故** | uptime 2d 11:37（連續、無重開）；GPU Memory Used 228 MiB（idle）；Engine reset 1（baseline 1，同一 event）、Oops 0、OOM-kill 2（baseline 2，同一 event）、zombie 0；docker owner containers：open-webui, artex-postgres-1, artex-docker-socket-proxy-1 healthy（+ artex-gateway/artex/juice-shop up）。**0 事故**（全部 CPU compile/test/probe；無 GPU kernel、無 reset、無 OOM、無 SSH 斷）。host RAM 31 GB、測試期間用了 <1 GB；`/tmp/xuan-xpu-p53` 共 ~120 MB（保留）。 |
| **未完成（Phase 54）** | av-vd / video-vae-encode 的 icpx 修復仲差 36 個 error（主要係缺少 declarations / 深 namespace / bit_cast C++17 / Arena member 等）；`xpu-vae-perf-opt` 5 個 test-vs-impl 爭議（FP32 default、conv1d L、RVQ codebook 佈局）；`xpu-h3-ckpt-loader` 5 個 message-substring 爭議 + i8fast marker 語義；`phase51-integration.patch` 對 p51 tree；schema gate 全套 host build；GPU parity/benchmark（下階段，需 GPU）；B1–B12 artifacts（B1 proj_out layout gold、B2 q_norm/k_norm staging、B3 bf16 mirrors、B4 upsample_rates、B5 upscaler schema、B6 embed_proj、B7 stage-c GPU smoke、B8 oneDNN perf、B9 encoder checksum、B10 audio resblock、B11 NVFP4 golden、B12 fp8 scale_stride）；p50c/p50d/p50e（NIMNIM 自家模組）尚未 B70 compile/驗證。 |

---

## 1. 背景與本階段目標（item 171）

Phase 52 完成 omni 官方 b3 benchmark（omni cold 267.57 s / port warm 292.65 s，我們慢 11–15%）。NIMNIM cross-review 找到 pending modules 40+ findings（compile error、98,304 WI 截斷、attention_outproj indexing、host-deref device pointer、E4M3 decoder、`__hip_bfloat16` 未定義、convT1d bias seed、bf16 residual garbage、pinned-staging refill race）並交付（UNCOMPILED）impl1：`wjr-pending-crossreview-impl1.tar.gz`（7 module patches / fixed trees / IMPLEMENTATION-NOTES / B1–B12）。本階段（照任務）：
1. 建立 `/tmp/xuan-xpu-p53` clean tree（解 tar 唯讀參考；copy bot-2 pending modules + ckpt-loader；按 NOTES/patches 套修正到副本）。
2. 真正 compile + host tests（B70 g++/cmake），修 compile/API/型別/CMake 問題並記錄 patch；真實數字；icpx -fsycl 少量 compile check。
3. checkpoint schema gate / 真實模型唯讀 probe（classify DIRETLY READABLE / NEEDS ADAPTER / NOT PAINLESS）；試 schema gate compile、留意 phase51-integration.patch 整合。
4. 文件/交接：`XPU_PORT_PHASE53.md`、`xpu/phase53/patches/`、`samples/p53_integration/`。

### 環境
- 本地 host（ubuntu，4 cores）冇 g++/cmake/icpx；B70（10.9.1.30，`ssh b70`）有 g++ 13.3.0、cmake 3.28.3、ninja、oneAPI 2026.2.1（icpx 2026.2.1.20261118）、dnnl 2026.1。**所有 compile/test/probe 都在 B70 做**（CPU-only，無 GPU kernel）。
- bot-2 / NIMNIM 原饐只在本地 host 有（`/home/node/.orca/bots/{bot-2,nimnim}`），B70 冇 → 我由本地 tar-stream 到 B70 的 `/tmp/xuan-xpu-p53/{nimnim_fix,modules}`；用 `tar czf - | ssh b70 tar xzf -` 拷（唔動原饐）。
- `/tmp/xuan-xpu-p53` 總 ~120 MB（B70 /tmp 有 286 GB）。

---

## 2. 工作樹與 patch 套用記錄

### 2.1 `/tmp/xuan-xpu-p53` 內容（B70，保留）
- `nimnim_fix/wjr-pending-crossreview/{FINDINGS.md,IMPLEMENTATION-NOTES.md,README.md,patches/,fixed/}`（唯讀參考）
- `modules/` = bot-2 原樣副本（xpu-dit-lora、xpu-model-compat、xpu-stage-c-upscale、xpu-stage-e-detailx2、xpu-video-vae-encode、xpu-vae-perf-opt、xpu-av-vd、xpu-h3-ckpt-loader）
- `fixed_xpu-<m>/` = impl1 patch 套用後（或 stage-c 用 fixed tree、stage-e 用 bot-2 newer）再經本階段修正的樹
- `patches_out/` = `p53_fixes_<m>.patch`（本階段修正）；`patches_inputs/` = `phase51-integration.patch`、`p50_h3_ckpt_schema_gate.patch`
- `p50_gate/xpu-pipeline/` = p50 copy + schema gate patch + 我修好的 h3_ckpt_schema.hpp
- `stubinc2/sycl/sycl.hpp` = 本階段自用的 **host-only SYCL shim**（queue/event/handler/range/id/nd_range/nd_item/malloc_host/malloc_device/free + `__hip_bfloat16` struct）；只用於 g++ host test，**唔上 GPU**。因為真 oneAPI `<sycl/sycl.hpp>` 只可在 icpx -fsycl 下用（g++ 唔食）。
- `logs_final/`（host_matrix.txt、final_tests.txt、icpx_results.txt、probe_results.txt、各 build/cmake log）
- `build_host/`（最初 cmake 嘗試）
- `stage-e_fixed_6600B/` = impl1 fixed stage-e（舊 272 行）對照

### 2.2 套用結果
| module | bot-2 → impl1 patch | 結果 |
|---|---|---|
| xpu-av-vd | `git apply --check -p1` rc=0 | 套用後 == fixed tree（diff 無差異）；之後本階段修正 |
| xpu-dit-lora | rc=0 | 同 == fixed tree |
| xpu-model-compat | rc=0 | 同 == fixed tree |
| xpu-vae-perf-opt | rc=0 | 同 == fixed tree |
| xpu-video-vae-encode | rc=0 | 同 == fixed tree |
| xpu-stage-e-detailx2 | rc=0 | **patch 只改 CMake genex**（bot-2 tree 已係 newer，冇其他改動）→ 保持 bot-2 tree 為 base |
| xpu-stage-c-upscale | **rc=1（conflict）** | bot-2 base 不同（bot-2 tree 的 test 檔 266 行 vs patch base 的…；patch 係對 `ref-wjr-pending` 的 base）；用 **NIMNIM `fixed/xpu-stage-c-upscale` 整棵** 為 base（== 我套用後在 stage-c 的直接結果） |

**技術說明**：impl1 patch 的 base 係「delivered tarball」（即 `ref-wjr-pending/` 的 pristine），而 bot-2 目錄的 stage-c 已經係 partially-fixed（同 ref-wjr-pending 有 8 個檔有差）；其他 6 個 bot-2 目錄 == ref-wjr-pending so patch 適用。stage-e 是「bot-2 目錄 newer than impl1 fixed」（28.6 KB src vs 10.9 KB）→ 以 bot-2 為 base 是合理選擇（新 API：plan_tiles/EnhanceConfig/launch_detail_*），記錄。

### 2.3 本階段修正 patch（`xpu/phase53/patches/p53_fixes_*.patch`）
- `p53_fixes_xpu-stage-c-upscale.patch`（134 KB; 對 `modules/xpu-stage-c-upscale` → `fixed_xpu-stage-c-upscale`，含 impl1 patch 的效果+我的修正）
- `p53_fixes_xpu-stage-e-detailx2.patch`（85 KB）
- `p53_fixes_xpu-av-vd.patch`（87 KB）
- `p53_fixes_xpu-vae-perf-opt.patch`（30 KB）
- `p53_fixes_xpu-model-compat.patch`（25 KB）
- `p53_fixes_xpu-video-vae-encode.patch`（21 KB）
- `p53_fixes_xpu-dit-lora.patch`（12 KB）
- `p53_fixes_xpu-h3-ckpt-loader.patch`（18 KB；對 pristine tarball）

> 注意：stage-c / stage-e / av-vd 的 p53_fixes patch 內含 impl1 patch 的內容（因為 `modules/` 是 pristine，`fixed_` 是 impl1+本階段）——所以重現步驟 = (1) 拷 bot-2 → (2) 套 impl1 patch（stage-c 用 fixed tree 整棵）→ (3) 套 p53_fixes patch。dit-lora/model-compat/vae-perf-opt/video-vae-encode 同理。ckpt-loader 冇 impl1 patch（NIMNIM 自家模組），p53_fixes 直接對 pristine。

### 2.4 host-only SYCL shim（`/tmp/xuan-xpu-p53/stubinc2/sycl/sycl.hpp`）
g++ host test 需要 `<sycl/sycl.hpp>` 的一小撮 API：`sycl::queue`（default ctor、`submit`、`memcpy`、`wait`）、`handler::parallel_for`（range/nd_range）、`range/id/nd_range/nd_item`、`event`（wait，**冇 operator bool**（同 real SYCL 一樣）——所以我改用 `have_ev` flag，讓 host 同 icpx 一致）、`malloc_device/malloc_host/free`、`__hip_bfloat16`（只有 fallback struct 供 host test）——注意我把它寫得 *同 real SYCL 一樣嚴格*（例如 `sycl::event` 唔可以 if、`nd_item` 冇 `get_linear_id()`），咁 g++ 測到同一個問題（我是在 icpx 才發現 get_linear_id 的）。⚠ 這個 shim **唔係** team's `xpu-superbuild/common/sycl/sycl.hpp`（該哥在 B70 真實 oneAPI 存在時會 include_next 真 SYCL header，會對 g++ 產生 std:: 污染；本階段唔用）。教訓：**日後 host compile 要謹慎設計 shim**（team 的 canonical stub 用 `using namespace sycl` + sycl::min/max 會令 std::min/max ambiguous 喺 g++；我這個 shim 冇提供 sycl::min/max 就 OK）。

### 2.5 `xpu-superbuild` / CMake：module CMakeLists `find_package(SYCL REQUIRED)` 冇 FindSYCL（CMake 冇內建）→ 要用 toolchain 或直接 icpx；`xpu-video-vae-encode` CMakeLists 有 `// ----` 註釋（CMake parse error；impl1 patch 冇修這個；本階段喺 CMake 檔未修，只用直接 g++/icpx 命令）——記為 minor blocker。

---

## 3. 真正的 host compile/test 結果（B70 g++ 13.3.0）

### 3.1 真實矩陣（最終狀態，重跑後）
| module | test | compile | result | 備註 |
|---|---|---|---|---|
| xpu-dit-lora | test_dit_lora | g++ rc=0（0 error） | **11 run, 11 passed, 0 failed — ALL PASSED** | impl1 patch 後 31 errors 我修（見 §3.2）；2 個 bf16 絕對閾值改為 relative（bf16 output 8-bit ULP） |
| xpu-model-compat | test_model_compat | rc=0 | **8 run, 8 passed, 0 failed — ALL PASSED** | test 4 的 fp8 e4m3 期望修正為 1.375；e5m2 1.0 常數 0x78→0x3C（0x78 = 32768）；f16 subnormal decode 修正（2^-15 roundtrip） |
| xpu-stage-c-upscale | test_stage_c_upscale | rc=0 | **passed=32, failed=0** | header namespace 冇 close、using namespace sycl（std::min/max）、parser 2 bugs（metadata-skip/`return true`）、`pstr` advance、SafetensorsView ctor、StageCResidency 缺失、test writer header-length bug |
| xpu-stage-e-detailx2 | test_stage_e_detailx2 | rc=0 | **passed=32, failed=0** | member/accessor 名衝突、brace 缺失、`<cmath>`/INFINITY、`plan_tiles` private→public、SafetensorsView default ctor |
| xpu-vae-perf-opt | test_vae_perf_opt | rc=0（g++ + shim） | **passed=54, failed=5** | 5 fail 全部係 test expectation vs 實作/header 爭議（見 §3.3）；修了 std::expf×3、get_linear_id、qout 型別、雙 main、ambiguous ctor、nullptr queue、sqrtf、conv3d_bf16 少 output 參數 |
| xpu-h3-ckpt-loader | test_h3_ckpt_schema | rc=0（C++17） | **141 checks, 5 failed** | 全部 message-substring 期望 + i8fast marker 語義（見 §3.4）；修了多個真 bug（§3.4） |
| xpu-video-vae-encode | test_vae_encode_opt | **g++ 未 build 完**（仍有 ~60+ errors；不是 test 的錯） | — | 冇 host test 成功；icpx：onednn_conv3d rc=0，其他 TU 21 errors |
| xpu-av-vd | （無 host test） | icpx 15 errors | — | 冇 host-only TU；icpx 失敗（見 §4） |

### 3.2 dit-lora 的 compile errors 同修正（`p53_fixes_xpu-dit-lora.patch`）
1. `dtype_code`/`dtype_size` 在 `LSafetensorsView::parse_header` 內使用但定義在 class 之後 → **加前向宣告**（`static int8_t dtype_code(const std::string&); static size_t dtype_size(int8_t);`）。
2. `LSafetensorsView` 的 copy ctor 被 delete 但冇 default ctor → `LSafetensorsView st;` 係 compile error → **加 `LSafetensorsView() = default;`**（2 處使用：probe_dit/load_lora）。
3. `fail(err, ...)` 係 `LSafetensorsView::fail` private static，但 DitLoraLoader/DitLoraAdapter 的 20+ 個 call site 它唔在 scope → **加 namespace-level `inline bool fail(std::string*, const std::string&)`**（anonymous namespace）。
4. `bf16_rne`/`dequant_int8_row`/`quant_int8_row`/`hadamard_convrot_f32`/`gemm_f32` 定義在 anonymous namespace（同 header 的 `xpu_dit_lora::` 宣告係唔同 function）→ 呼叫 ambiguous；**把 5 個定義搬出 anonymous namespace**（成為 `xpu_dit_lora::` 真 function）。
5. `vec.assign(t.data, t.data + t.numel())` on `std::vector<Bf16>`（4 處）→ `reinterpret_cast<const Bf16*>`；`const_cast<float*>(tgt.weight_scale_device)` 係 const_cast from `const void* const` → `const_cast<float*>(reinterpret_cast<const float*>(...))`。
6. test：`max_diff < 1e-2` 絕對閾值對 bf16 output（max_ref=4.45 → 0.0154 diff = 0.35%，bf16 ULP 0.39%）→ 改成 `1e-2 * max(1, max_ref)` 並加註。
7. test 的 `bf16_rne` 等原有 PASS；11 tests 全 PASS。

### 3.3 vae-perf-opt 5 個 FAIL（test-vs-implementation/header 爭議）
- **`FP32 => fast path disabled`**：test（`test_config`）期望 default config `fast_path_enabled()==false`，但 header `VaePerfOptConfig::precision` 的 default 係 `VaePrecision::BF16`（bot-2/impl1 都係），所以 default=true。**沒改 header default**（唔係我單方面決定 product behavior）記為 test/header 爭議。
- **`conv1d out length 2`**：test 用 L=3、Kw=1 但期望 out_L=2；`out_L = L-Kw+1 = 3` → **test expectation 錯**（comment 自己寫 `in[6] // 1x2x3`、`out[4] // 1x2x2`；實作公式正確）。無改 code。
- **`rvq q1 -> k=1` / `rvq out[2]=3` / `out[3]=4`**：test 期望 codebook 係 shared `[codebook_size, codebook_dim]`（`cb[0] = [[1,2],[3,4]]`），實作/header signature 係 per-quantizer `codebook[qq*codebook_size*codebook_dim + k*codebook_dim + d]`；q1 input=[3,4] 相比 q1 的 codebook [5,6,7,8] → 係 k=0（距離 [5,6] 較近）→ test 的期望 k=1 與佈局矛盾。**未改 code**（要 owner 決定佈局語義）。  
- **修了**：`std::expf`×3 → `std::exp`；`nd_item.get_linear_id()` → `get_global_linear_id()`（**icpx error**）；`float* qout = quant_out` → `__hip_bfloat16*`；`std::sqrtf` → `std::sqrt`；test 的 `__hip_bfloat16(0x3F80u)` → `static_cast<uint16_t>`；`*reinterpret_cast<sycl::queue*>(nullptr)` → `sycl::queue q_dummy;`；`conv3d_bf16` call 少 `dummy_out` 參數；**雙 `int main()`**（刪掉第一個，tests 8–12 是死碼的己 issue，修完 11 個 tests 都跑到）。
- `test_fast_path_disabled` 的 conv3d 用 dummy queue；fast path 自己 check cfg_.precision 在喺 touch q 之前所以唔會 deref。

### 3.4 xpu-h3-ckpt-loader 的 5 個 FAIL（message-substring 期望）
- `contains(err, "expected")` → JSON parser 實際回 "bad number"（"{\"a\":}" 中 `}` 唔係 value）→ **code 係 fail-closed 正確**；**test 期望唔夾**。
- `beyond the data region` → 實際 `tensor 'adaln_t_table' byte count 0 != numel x sizeof(F32) = 40`（byte-count check 在 offset-region check 之前 fire；如係 chunk 大小 0 都 fail-closed）→ **test 期望唔夾**。
- 非 JSON：實際 `implausible header length 8680820740569200760`（64 bytes 'x' 被當 header length）→ **test 期望 "JSON"** 唔夾。
- `i8fast-w8a8-norot`（test marker `{"convrot":true,"convrot_groupsize":256,"per_row":false}`）：classifier 判 VALIDATED（convrot:true、無 per_row、有 [N] per-row scale → validated）；test 期望 ADAPTER_REQUANT → **marker 語義爭議**（test 名字叫 "norot" 但 marker 係 convrot:true）→ 要 owner 確認。
- 另外 `validated` 的兩個真實 ckpt 判 ADAPTER_LOSSLESS 唔係 VALIDATED（見 §5）——同理「classifier 對 marker 的要求」與 NIMNIM NOTES 預期唔符。

### 3.5 ckpt-loader 真正 bug（我修的，全部係 NIMNIM 自己未 compile 所以未見）
1. header 中 `json_parse` 在 616 行使用但定義在 1099 行 → 加 forward decl。
2. `verdict_name`/`component_name` 非 inline in header → 2 TUs link multiple definition → `inline`。
3. `JsonValue::get_num` 回 **bool** → `convrot_groupsize` 讀成 1（所以真野 `convrot_groupsize:256` 被當 1 → UNSUPPORTED；修後 256）→ 改回 double。**大 bug**。
4. `Hadamard256::init()` Kronecker 迴圈 `n = 4 << step`（4,8,16）→ `h` 只有 64x64（`h` 預設 assign 256*256 但被 move cur 蓋掉）→ test memcmp 256x256 → **ASAN heap-buffer-overflow**（segfault under normal build）；修 `4 << (2*step)`（4,16,64→16,64,256）。同理 test 的 Kronecker cross-check 迴圈。**這令整個 test suite 在 ASAN 下 crash；固定後 141 checks 可跑完。**
5. `test_h3_ckpt_schema.cpp` 冇 `tensor()` helper（7 個 call site）→ 加 `tensor(name,dtype,shape,payload)`（header-only 時計 declared_bytes）同 2-arg `tensor(name,json)`（marker）。
6. `normalize_checkpoint` 的 `fail(&r, ...)` 只寫 local `r` 冇 copy 到 `*report` → 所有 failure 回 empty message；加 `H3_FAIL_OUT(report, r, call)` macro 同步。
7. `requant-*` action 的 `out_dtype` 維持來源 dtype（BF16/F16），但寫出係 int8 → header 聲 2 bytes/elem 而 payload 1 byte → 輸出檔自己 header offsets 唔符（re-classify 變 UNSUPPORTED）；改 p.out_dtype="I8"。
8. `test_h3_ckpt_schema.cpp` 的 E5M2 常數 0x78（=32768）寫成 1.0（1.0 係 0x3C）→ 改；`f16_to_f32` subnormal 全部當 0 → 修 decode（man * 2^-24）→ test 2^-15 roundtrip PASS。
9. `normalize_checkpoint` 的 `convert` for already-VALIDATED 的 message「VALIDATED」期望 → 修 #6 後 message 出現 → PASS。

---

## 4. icpx -fsycl syntax check（B70 oneAPI 2026.2.1，唔跑 GPU）

| module | cmd | 結果 |
|---|---|---|
| xpu-vae-perf-opt | `icpx -fsycl -std=c++20 -fsyntax-only -I include src/vae_perf_opt.cpp` | **rc=0**（0 errors）——先修 `nd_item::get_linear_id()`→`get_global_linear_id()`、`std::expf`→`std::exp`、`float* qout`→`__hip_bfloat16*` |
| xpu-stage-c-upscale | `icpx -fsycl -std=c++20 -fsyntax-only -I include -I src src/stage_c_upscale.cpp` | **rc=0**——先修 `if (prev_ev)`（sycl::event 唔 contextually convertible）→ `bool have_ev` flag |
| xpu-stage-e-detailx2 | `icpx -fsycl -std=c++20 -fsyntax-only -I include -I src src/stage_e_detailx2.cpp` | **rc=0** |
| xpu-video-vae-encode: onednn_conv3d | `icpx -fsycl -std=c++17 -fsyntax-only -I include -I src src/onednn_conv3d.cpp` | **rc=0**——先修 `Conv3dSpec`→`sycl_kernels::Conv3dSpec`、加 `#include <oneapi/dnnl/dnnl_sycl.hpp>`、`make_stream(eng, &q)`→`make_stream(eng, q)`（2026.1 要 reference）；`std::expf`→`std::exp`（sycl_kernels.cpp） |
| xpu-video-vae-encode: 其餘 TU | `icpx -fsycl -std=c++20 -fsyntax-only -I include -I src src/sycl_kernels.cpp src/enc_planners.cpp src/video_vae_encode_xpu.cpp` | **21 errors 殘留**：`std::bit_cast`（C++17；需要 C++20）、`static_cast<char*>` from `const float*`（2 處 memcpy cast；同 stage-c 的 reinterpret_cast 問題）、`VideoVaeEncoderXpu(VideoVaeEncoderXpu&&)` out-of-line 冇 declaration、`s.starts_with`（C++20 但 std::string 冇；要用 starts_with 自實作）、`malloc_device`/`free` 呼叫唔配（sycl::free 要 queue second arg?）、`std::vector<signed char>::memcpy`、`const std::vector<float>` 唔可 call、`is_staged` member 缺、`encode_tile_moments_device` member 缺等（**整 module 之前從未 compile，唔係一兩個 line 可修**） |
| xpu-av-vd | `icpx -fsycl -std=c++20 -fsyntax-only -I include -I src -I ../fixed_xpu-vae-perf-opt/include src/av_vd_xpu.cpp src/sycl_kernels.cpp` | **15 errors 殘留**：`__hip_bfloat16` 已由 xpu_av_vd::kernels 搬到 global（修正 1 個 big 類）；仲有 `for_each_1d` 未限定（`kernels::for_each_1d`）、`SafetensorsView` 冇 default ctor、`AudioConvT1dView::dilation` 缺、`decode_chunk_optimized` 定義 out-of-line 但 class 冇 declaration、`ws` 呼叫配唔到、`AudioDecodeWorkspaceBounds` 唔係 member、`audio_decode_workspace_bounds` 回 int 而唔係 struct、`size_t&` bind to temp 等多個結構性問題 → 唔係本階段能完成的修復 |

**教訓**：team 的 `xpu-superbuild/common/sycl/sycl.hpp` host stub 和真 oneAPI 有唔少語義差距（`event` operator bool、`nd_item` 冇 `get_linear_id`、`malloc_device` 簽名）；用 g++ host test 通過唔代表 icpx 通過。**強烈建議**：任何 host test claim 只能 claim 自己 compile 通過的 API 子集；「standalone host compile」講法要加上「需要 shim」的 caveat。

---

## 5. Checkpoint schema gate / 真實模型唯讀 probe（B70）

### 5.1 工具與方法
- 編譯：`g++ -std=c++17 -O2 -I include src/h3_ckpt_adapters.cpp tools/h3_ckpt_convert.cpp -o /tmp/h3_ckpt_convert`（fixed 我修的 header/src）。
- 方法：`h3_ckpt_convert --probe-only --in <file>`，**唯讀**：只讀 safetensors header（8-byte length + JSON），marker payload 用 fseek/fread 讀 `comfy_quant` 的 U8 JSON（唔讀 weights、唔 mmap 整檔）；一次一個 file。**冇改/搬任何 model file**。
- 結果存 `/tmp/xuan-xpu-p53/probe_results.txt` → `samples/p53_integration/probe_results.txt`（共 31 個 file）。

### 5.2 分類表（DiT, `--probe-only`；verdict = classifier 的 4 級）
| file（diffusion_models/） | verdict | 真實 message / 細節 | 我們評估 |
|---|---|---|---|
| **minimax_h3_ref2va_pruned_int8_convrot**（validated） | **ADAPTER_LOSSLESS**（200 lossless, 0 validated） | 200 個 module 都係 `convrot int8 with weight_scale [N,1]: flatten to [N] (bit-identical dequant semantics)` | **DIRECTLY READABLE**：p6 loader 讀 numel（`reshape(-1)`）可以直讀；classifier 的要求（flatten [N,1]→[N]）係 bit-identical，唔過會 fail-closed（probe gate 會擋）——需 owner 決定 gate 條件（見 §5.3） |
| **minimax_h3_fl2va_pruned_int8_convrot**（validated） | **ADAPTER_LOSSLESS** | 同上 | 同上 |
| `diffusion_models/MiniMaxH3/…ref2va / fl2va`（同檔的 subdir 版） | ADAPTER_LOSSLESS | 同上 | 同上 |
| `10Eros_Max_h3_8stepTURBO_beta7_fix1_int8.safetensors` | ADAPTER_LOSSLESS | 200 lossless（同 validated 家族） | 可讀（同上）；「TURBO」8-step 蒸餾 schedule 可能需要 shift 參數（不在 classifier 範圍） |
| `10Eros_Max_h3_raw_beta7_int8.safetensors` | ADAPTER_LOSSLESS | 200 lossless | 同上 |
| `dasiwa_minimax_h3_ref2va_v5xs_pruned_graviton_turbo_int8_row-wise_convrot_runtime_mixed.safetensors` | ADAPTER_LOSSLESS | 200 lossless-adapter | 同上（row-wise [N,1]） |
| `10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors` | **UNSUPPORTED** | `adaln_t_table dtype BF16 (expected F32)`、`rope.inv_freq dtype BF16 (expected F32)`；modules: 180 lossless + 20 bf16-island | **NOT PAINLESS**（HF islands 要 mixed GEMM or requant；adaln_table BF16 要轉 F32） |
| `10Eros_Max_h3_8stepTURBO_beta7_fix1-native_int8_protected_edges_HQ.safetensors` | UNSUPPORTED | 同上（180 lossless + 20 bf16-island；adaln/rope dtype） | NOT PAINLESS |
| `10Eros_Max_h3_8stepTURBO_beta7_int8HQ.safetensors` | UNSUPPORTED | 同上 | NOT PAINLESS |
| `10Eros_Max_SingularityV2_PRISM2_PikaFlex_0.85_int8HQ.safetensors` | UNSUPPORTED | `rope.inv_freq dtype F16 (expected F32)`（200 lossless） | NOT PAINLESS（rope dtype；其餘 int8 convrot ok） |
| `singularity_v2_x_10eros_PRISM_DMAD_PDMD_int8.safetensors` | UNSUPPORTED | `rope.inv_freq dtype F16 (expected F32)`（200 lossless） | NOT PAINLESS（同上） |
| **`fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors`** | **UNSUPPORTED** | `checkpoint carries to_gate_compress layers (FastH3 VSA sparse-attention coarse branch [S9])… also an 8-step distilled schedule (video shift 10/12 [S9]) — NOT PAINLESS` + `DiT block census: 18 of 50 validated blocks missing (highest index seen: 31)`（42-of-50 → 缺 18） | **NOT PAINLESS**（VSA 冇 path、42/50 block、8-step schedule、rank-16 AdaLN） |
| `qwen_image_edit_2511_int8_convrot.safetensors` | UNSUPPORTED | `unrecognized checkpoint: no MiniMax-H3 DiT/TE/VAE tensor-name families found among 3614 tensors` | NOT PAINLESS（不同架構：Qwen-Image） |
| `seedvr2_3b_fp16.safetensors` | UNSUPPORTED | `DiT block census: 18 of 50 validated blocks missing (highest index seen: 31); a shorter pruned graph (e.g. FastH3 Trim 42-of-50)` | NOT PAINLESS（不同架構 / block census） |
| `seedvr2_3b_int8_convrot.safetensors` | UNSUPPORTED | 同上 | NOT PAINLESS |
| `vae/minimax_h3_video_vae_int8_convrot.safetensors` | UNSUPPORTED | `video VAE checkpoint: … validated XPU VAE decoder consumes the int8 ConvRot layout only (Phase-2 design for fp16 dequant / detail-X2, format unidentified in public …)` — component=video VAE（classifier 只對 DiT 做 module 分類；對 video VAE 一律 UNSUPPORTED message） | **DIRECTLY READABLE by the validated VAE path**（component 係 video VAE，classifier 係 DiT-only gate；**唔應該 block**） |
| `vae/minimax_h3_video_vae_fp16.safetensors`、`vae/MiniMaxH3/…_fp16` | UNSUPPORTED | 同上（video VAE component） | NOT PAINLESS（fp16 要 dequant at load） |
| `vae/MiniMax-H3-X2-Detail-v1.safetensors`、`…_int8_convrot`、`vae/h3_x2_stream/ab3_x2_vae.safetensors` | UNSUPPORTED | 同上（video VAE component） | UNKNOWN → probe：component 分類為 video VAE；detail-X2 format 未識別（Phase-2 design） |
| `vae/minimax_h3_audio_vae_fp32.safetensors`（+MiniMaxH3/ subdir） | UNSUPPORTED | `unrecognized checkpoint: no MiniMax-H3 DiT/TE/VAE tensor-name families found among 917 tensors` | NOT PAINLESS（audio VAE 唔在 3 families；classifier 唔識） |
| `vae/ema_vae_fp16.safetensors` | UNSUPPORTED | `unrecognized … 250 tensors` | NOT PAINLESS（唔係 H3） |
| `vae/qwen_image_vae.safetensors` | UNSUPPORTED | `unrecognized … 194 tensors` | NOT PAINLESS |
| `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | UNSUPPORTED | `text-encoder checkpoint: the standalone TE supports only the int8 ConvRot qwen3vl schema; NVFP4_AWQ … and qwen_2.5_vl fp8 variants are Phase-2 design work` | **DIRECTLY READABLE by the validated Phase-11 TE path**（int8 convrot）; classifier 係 DiT-only gate → 唔應 block |
| `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | UNSUPPORTED | 同上 | NOT PAINLESS（NVFP4_AWQ：fp4 dequant + blocked scales + pre_quant_scale） |
| `text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors` | UNSUPPORTED | 同上 | NOT PAINLESS（不同 arch + fp8） |
| `latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_bf16/fp16.safetensors` | UNSUPPORTED | `unrecognized checkpoint: no MiniMax-H3 DiT/TE/VAE tensor-name families found among 322 tensors` | **NOT PAINLESS / UNKNOWN** — Stage C upscaler：classifier 唔識 upscaler key schema（B5）→ 需 real key list forward（NIMNIM B5） |
| `checkpoints/…`、`loras/…` | （未逐一 probe；唔相關） | — | LoRA 由 xpu-dit-lora 處理（唔在 classifier 範圍） |

### 5.3 關鍵 discrepancy / gate 影響
- **兩個 validated checkpoint 判 ADAPTER_LOSSLESS 唔係 VALIDATED**（NIMNIM NOTES 的 gate 判準寫「如唔係 VALIDATED → detector 常數錯」）。原因：真檔有 200 個 `comfy_quant` marker（`{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}`）和 `weight_scale [N,1]`，classifier 的規則要求 `convrot && per_channel`（[N]）→ VALIDATED；對 `[N,1]` 則走 `scale_is_matrix_row` → lossless（需 flatten）。
- 實務上 **p6 loader 讀 numel**（tela weights.py:367 reshape(-1)）→ [N,1] 可以直接讀。所以：**probe gate 若當「ADAPTER_LOSSLESS 就要 normalize」會擋住我們一直在用的兩個 validated checkpoint**。這係 NIMNIM gate 的一個 classifier 偏差（應該把「convrot + [N,1] 或 scalar + 有 marker」視為 VALIDATED for p6，另 flatten 只是 canonicalization）。記錄在報告，等 owner 決定（我冇改 classifier 語義，遵循 NIMNIM 的設計；**沒有改動 validated pipeline**）。
- **`to_gate_compress`/VSA、42-block、rank-16、HF islands、NVFP4-AWQ、fp8、fp16 VAE、detail-X2、upscaler**：NOT PAINLESS（真實 message 如上）。
- **「DIRECTLY READABLE」set（我們 validated path 可讀）**：兩個 validated DiT（+4 個 con 家族：TURBO_fix1_int8、raw_int8、dasiwa、TURBO_beta7_fix1_int8）→ 但 classifier 講 ADAPTER_LOSSLESS；video VAE int8_convrot、TE int8_convrot → classifier 講 UNSUPPORTED（component 唔係 DiT）。**所以 schema gate（pipeline probe gate）唔應該套在 TE/VAE 的 path，只可套在 DiT probe**（NIMNIM 的 patch 正是只 gate P6DiTBackend::probe()，保持 TE/VAE untouched — 好）。

### 5.4 schema gate patch 驗證
- `p50_h3_ckpt_schema_gate.patch`（NIMNIM 1131 行；+新增 xpu-pipeline/include/h3_ckpt_schema.hpp，+dit_adapter.cpp gate）：套在 `/tmp/xuan-xpu-p53/p50_gate/xpu-pipeline`（p50 tree copy）→ `git apply` **乾淨 rc=0**；之後我 sync 咗我修好嘅 h3_ckpt_schema.hpp（否則 header 的 bugs 會令 gate compile 唔到）；`g++ -std=c++20 -fsyntax-only -I xpu-pipeline/include -I xpu-pipeline/src xpu-pipeline/src/dit_adapter.cpp` → **rc=0**。
- 冇做全套 xpu_pipeline build/link（時間；p50 tree 需要整套超 build + 多個 modules）。NIMNIM NOTES 講 faile-path 的行為（fake path 跳過 gate、"device open fails closed"）冇在此重測。

### 5.5 phase51-integration.patch
- bot-2 `phase51-integration.patch`（15 KB）目標：`phase51/work/xpu_pipeline.{hpp,cpp}`。在 repo 內 `xpu/phase51/work/` 係**空目錄**（p49 有 `xpu/phase49/work/xpu_pipeline.cpp`；p51 只有 patches/ 同空 work/）。**冇現成 Phase 51 tree 可對 patch 就地套** → 未 apply、未 compile。記錄為 blocker（需 p51 tree 來源）。未改我們 validated Phase 51 pipeline 行為（注：Phase 52 的 port 係用 Phase-11 runner 嘅 libp10dit.so，唔係 Phase 51 pipeline）。
- 閱讀：patch 係 additive：在 PipelineConfig 加 LoraConfig/ModelCompatConfig/StageCUpscaleConfig/StageEDetailX2Config，include 4 個 header（`xpu_dit_lora/dit_lora.hpp`、`xpu_model_compat/model_compat.hpp`、`xpu_stage_c_upscale/stage_c_upscale.hpp`、`xpu_stage_e_detailx2/stage_e_detailx2.hpp`）；`using namespace xpu_dit_lora;` —— 一個 issue：`xpu_stage_e_detailx2` 目前 header 有 `using namespace sycl;` 喺 namespace scope（我已改）；`xpu_stage_c_upscale` 同樣（已改）。`stage_c_upscale.hpp` 個 namespace 之前冇 close（已修）會令 include 佢嘅 TU 爆 std:: —— **若套呢 patch 到 p51 tree，先要用我修好的 header**。

---

## 6. Critical findings 靜態驗證（對應 NIMNIM FINDINGS top-5 / TOP-5 之修正）

| finding | 位置 | 修正狀態 | 證據 |
|---|---|---|---|
| vae-perf-opt 9 個 fast path 98,304 WI 截斷 | `src/vae_perf_opt.cpp` | **fixed**（impl1） | `launch_capped_1d` 出現 14 次（`for_each_1d` + fused ops），每個都在 while 迴圈分批 ≤ kMaxWorkItems；`std::min(total,kMaxWorkItems)` 單次 submit 的舊寫法已在 patch 代碼內註明已改。我修了 `get_linear_id`（ops body 內）所以 icpx 都過 |
| attention_outproj_bf16 K/V row indexing | `src/vae_perf_opt.cpp` | **fixed**（impl1） | `k_base = qkv + dim + h*hdim`、`v_base = qkv + 2*dim + h*hdim`；loop `t` 用 `k_base[t*3*dim + d]`（唔再 anchor 在 row s）；grep 見 fixed 代碼註明 FIX。Host test 的 `ref_attention_outproj_separate` oracle 全 PASS（8 個） |
| host-deref device pointer（av-vd） | `src/av_vd_xpu.cpp`, `src/sycl_kernels.cpp` | **fixed**（impl1；仍有 15 個無關 icpx error） | `launch_patchify_mean`、`launch_append_registers_f32/bf16`、`launch_qkv_bidir_attn_uniform`、`cu_seqlens` host build + `q.memcpy`；`launch_rmsnorm_qk_rope` 的權重參數改 f32 的 `const float* norm_w`（唔再有 `float*` vs `__hip_bfloat16*` 的 call-site mismatch） |
| E4M3 decoder（OCP） | `include/model_compat.hpp` | **fixed**（impl1） | `exp=(bits>>3)&0xF`、`man=bits&7`、bias 7、NaN=0x7F only、0x7E=448、0x3b=1.375；tests 全 PASS（4 條 test） |
| pinned-staging refill race | `video-vae-encode/src/video_vae_encode_xpu.cpp`（+stage-c stage()） | **fixed**（impl1）；**vy 我修 `if (prev_ev)` → `have_ev` flag（icpx 唔准 event if）** | `stage()` 同 `upload_through_pinned_staging` 在覆寫 pinned 前 `prev_ev.wait()`（video-vae-encode 行 107/115 → 改成 `have_ev`）；stage-c 同樣（我改） |
| `__hip_bfloat16` undefined | 3 個模 | **fixed**（impl1）；av-vd 我搬出 kernels namespace 到 global（icpx 才見到） | vae-perf-opt header struct + static_assert(sizeof==2)；video-vae-encode 在 sycl_compat.hpp；av-vd 在 sycl_kernels.hpp（由 `namespace xpu_av_vd::kernels` 搬到 global） |
| bf16_add_1d 4-byte memcpy | av-vd | fixed（impl1） | `launch_add_inplace_bf16`（fixed tree） |
| convT1d bias seed | av-vd | fixed（impl1） | `launch_conv_transpose1d` 唔再 bias[0] seed |
| stage-c `upscale()` host math on device pointers | stage-c | **fixed（impl1 改成 device kernels）+ 我修 parser / header** | `for_each_1d` chunked kernels（`launch_*_dev`，all device pointers）；但 `upscale()` device path 唔係用真 GPU 測過（B7） |
| stage-c hostref bugs、`norm weights`、temporal conv/`post_norm_conv_out` | stage-c | fixed（impl1） | hostref tests PASS（denorm/conv3d/temporal/post_norm/pixel_shuffle），但 loader test 今晚先靠我修 parser 過 |
| E4M3/bf16/f16 inf/subnormal | model-compat | **fixed（impl1）+ 我修 f16 subnormal decode** | f16 subnormal roundtrip PASS |
| dit-lora fold 用 strength、per-pack | dit-lora | fixed（impl1） | 11/11 tests 全 PASS |
| ckpt-loader 的 classifier bugs | — | **發現並修 6 個新 bug**（§3.5） | 141 checks 可跑完（5 個 message-substring fail）；ASAN 由 crash → 可跑；`get_num` 修後 convrot_groupsize 正確 |
| oneDNN interop（engine/stream/scratchpad） | video-vae-encode | fixed（impl1）+ 我修 `sycl::queue&` 簽名 / include | onednn_conv3d.cpp icpx rc=0；但如果 runtime 要用要 B70 env build（XPU_VAE_USE_ONEDNN） |

---

## 7. B70 主機狀態 / 事故

- **無事故**：全程只有 CPU compile 同 host tests（g++/icpx 語法檢查/唯讀 probe）—— **冇跑任何 GPU kernel、冇 reset、冇 OOM、冇 zombie、冇 SSH 問題**。
- Pre-cleanup 檢查（2026-12-25 04:17 CST）：uptime 2 days 11:37（連續，冇重開）；GPU Memory Used 228 MiB（Tile0 avg/min/max/current 全部 228）；Engine reset **1**（baseline 1，同一條 `[201889…]` OLD event）、Oops **0**、`Out of memory: Killed process` **2**（baseline 2，同一 event DBus/systemd）、zombie **0**；owner 容器：open-webui（healthy）、artex-postgres-1（healthy）、artex-docker-socket-proxy-1（healthy）+ artex-gateway/artex/juice-shop Up（healthy 3 as expected）；host RAM Mem 31 GB、available ~29 GiB（min 期間唔低於 28）；B70 `df /` 84% used（286 GB free）。
- 我沒有開任何 `docker run`、沒有 touch owner venv、沒有碰 `~/h3-intel`（probe 唯讀）、沒有改 bot-2/NIMNIM 原檔（只拷到 /tmp）。
- `/tmp/xuan-xpu-p53` **保留**（~120 MB）供核對（fixed trees、patches_out、logs_final、probe_results、p50_gate、stubinc2）。其他 temp 檔：`/tmp/p53_*`、`/tmp/scrun*`、`/tmp/serun*`、`/tmp/h3run`、`/tmp/opencode`（由 ckpt test 寫入）、/tmp/scdbg3 — 小、可以清；報告講明 `xuan-xpu-p53` 保留。

---

## 8. 剩餘 / Phase 54 下一步

**必要（blockers）**
1. **av-vd 15 個 icpx error**：缺 `for_each_1d` 限定（`kernels::`）、`SafetensorsView` default ctor、`AudioConvT1dView::dilation`、`decode_chunk_optimized` 缺 declaration、`ws` 呼叫、`AudioDecodeWorkspaceBounds` 不是 member、`audio_decode_workspace_bounds` 回 type、`size_t&` temp 等 —— 需逐個修並做 host + icpx 雙重 compile；B7 GPU smoke 之後才可 `upscale()`/`decode` 真正驗證。
2. **video-vae-encode 21 個 icpx error**：C++17→20（bit_cast）、reinterpret_cast char* memcpy、move ctor declaration、starts_with、malloc_device/free 簽名、vector memcpy、Impl member 等。
3. **vae-perf-opt 5 個 test 爭議**：owner 要決定 (a) VaePerfOptConfig default precision 係 BF16 還是 FP32（header default BF16 vs test 期望 FP32）；(b) rvq codebook 佈局（shared vs per-quantizer）；(c) conv1d test 期望 out_L=2 但 L=3,Kw=1→3（test bug，應該改）。
4. **ckpt-loader 5 個 message-substring test + i8fast marker 語義**：owner 決定 test 期望/實作 message；i8fast marker `{convrot:true,per_row:false}` 應該 VALIDATED 還是 REQUANT（test 名 "norot" 但 marker 講 convrot:true）。
5. **schema gate 判準**：兩個 validated ckpt 判 ADAPTER_LOSSLESS 唔係 VALIDATED（真檔有 marker + [N,1]）→ gate 會擋我們一直在用的 checkpoint；需 owner 決定（建議：convrot+[N,1] 視為 validated，或 gate 只擋 UNSUPPORTED，ADAPTER_LOSSLESS 走 canonicalize）。
6. **phase51-integration.patch**：目標 `phase51/work/xpu_pipeline.*` 係空；要 p51 tree 真實來源先可 review/apply；若套，要先把 stage-c/stage-e 的 header fix（我已修）一起帶入。
7. **schema gate 全套 host build**：只做咗 dit_adapter.cpp syntax-only；要跑 p50 全 xpu_pipeline 的 build + 416-assertion host suite（NIMNIM §7）。
8. **GPU 事項（下一階段，需 B70 GPU）**：av-vd decode parity（非 opt vs opt）、stage-c `upscale()` GPU smoke（B7）、pinned weight checksum（B9）、audio resamplerates/hop（B4）、stage-e enhance（B7）、video-vae-encode oneDNN 性能/parity（B8）、stage-runtime 整合、B1–B12 artefacts（proj_out layout gold B1、q_norm/k_norm staging B2、bf16 mirrors B3、upscaler schema B5、embed_proj B6、audio resblock B10、NVFP4 golden B11、fp8 scale_stride B12）。
9. **p50c / p50d / p50e**（NIMNIM 自家 patch，`/home/node/.orca/bots/nimnim/p50-audio-out/`、`p50-torchexact-out/`、`xpu-h3-ckpt-loader`）未 B70 compile/驗證 —— 本階段只做了 ckpt-loader（find/修 6 bugs + 141 checks 5 fail）。
10. **NIMNIM `wjr-pending-crossreview-impl1` 的 6 modules icpx**：vae-perf-opt/stage-c/stage-e/onednn 過；av-vd/video-vae-encode 未過（如上）。

**其他（建議）**
- xpu-superbuild CMake：`find_package(SYCL REQUIRED)` 冇 FindSYCL → 要 `-DCMAKE_CXX_COMPILER=icpx` 或 toolchain file；video-vae-encode 的 CMakeLists 有 `// ---` 註釋（parse error）。
- host test 「compiles standalone」講法要加 shim caveat（team canonical stub 同 g++ 有 std 污染點）。
- NIMNIM FINDINGS 裏提到的 `f32_to_bf16_dev`/`bf16_to_f32_dev`（n > 98,304 回 false no-op）未修（impl1 冇修）；`ref_conv3d_bf16` weight index `ic*(Kh*Kw)` 應 `ic*Kt*Kh*Kw`（oracle bug）—— 本階段冇碰（需 owner 確認）。
- `xpu-stage-c-upscale` 的 `stage()`/`encode` 沒有 GPU 測過；`conv_out_channels != 4*out_channels` fail-closed 係固定。

---

## 9. 交付物
- `XPU_PORT_PHASE53.md`（本檔）
- `xpu/phase53/patches/p53_fixes_{xpu-dit-lora,xpu-model-compat,xpu-stage-c-upscale,xpu-stage-e-detailx2,xpu-vae-perf-opt,xpu-video-vae-encode,xpu-av-vd}.patch` + `p53_fixes_xpu-h3-ckpt-loader.patch`
- `samples/p53_integration/logs/{host_matrix.txt,final_tests.txt,icpx_results.txt,probe_results.txt,driver_host.log,cmake_*.log,build_*.log,run_*.log}`
- `samples/p53_integration/probe_results.txt`（31 files 分類 + 真實 message）
- B70 `/tmp/xuan-xpu-p53`（**保留**）、bot-2/NIMNIM 原檔未改、**未 commit**。

**參考命令（重現）**
```bash
# host tests（B70）
cd /tmp/xuan-xpu-p53/fixed_xpu-dit-lora && g++ -std=c++20 -O2 -I include src/dit_lora.cpp tests/test_dit_lora.cpp -o /tmp/p53_dl_test && /tmp/p53_dl_test
cd /tmp/xuan-xpu-p53/fixed_xpu-model-compat && g++ -std=c++20 -O2 -I include src/model_compat.cpp tests/test_model_compat.cpp -o /tmp/p53_mc_test && /tmp/p53_mc_test
g++ -std=c++20 -O2 -I /tmp/xuan-xpu-p53/stubinc2 -I /tmp/xuan-xpu-p53/fixed_xpu-stage-c-upscale/include /tmp/xuan-xpu-p53/fixed_xpu-stage-c-upscale/src/stage_c_upscale.cpp /tmp/xuan-xpu-p53/fixed_xpu-stage-c-upscale/tests/test_stage_c_upscale.cpp -o /tmp/p53_sc_test && (cd /tmp && /tmp/p53_sc_test)
# ckpt-loader（C++17）
cd /tmp/xuan-xpu-p53/modules/xpu-h3-ckpt-loader && g++ -std=c++17 -O2 -I include src/h3_ckpt_adapters.cpp tests/test_h3_ckpt_schema.cpp -o /tmp/h3_ckpt_test && (cd /tmp && /tmp/h3_ckpt_test)
# probe
/tmp/h3_ckpt_convert --probe-only --in /home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors
```
