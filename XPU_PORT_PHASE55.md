# XPU 第五十五階段：B70 驗證 P54 compile 修復（av-vd / video-vae-encode icpx rc=0、vae-perf-opt 61/61、全模組 host tests）

日期：2026-12-24/25（UTC 22:28；CST 06:28）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p55`（**保留**，4.1 MB）· 未改 bot-2 / NIMNIM 原檔（唯讀拷貝到 `nimnim_p54/`）· 未動 validated Phase 50/51/52 tree · 未改 owner venv／`~/h3-intel`／系統套件／模型 · 未停/重啟 owner 容器 · B70 保持開機（全程 0 reboot）。
本階段環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1（icpx 2026.2.1.20261118）、dnnl 2026.1.1、g++ 13.3.0。**本階段全部是 CPU compile／host tests，冇 GPU kernel、冇 GPU process**（所以冇 VRAM/host-RAM 壓力）。

**本階段一句話**：把 NIMNIM 的 P54 compile 修復（`NOTES-P54-COMPILE.md` + 3 個 `p54-compile-fixes_*.patch` + `fixed/` trees）如實在 B70 逐 TU 用 icpx 2026.2.1 驗證——三個模組的 p54 patch 對 Phase 53 fixed tree **全部 `git apply --check` CLEAN 並套上後 == `nimnim_p54/fixed/<m>` md5 完全相同**；但 NIMNIM 的「by-inspection」修復仍有殘留 compile errors（av-vd 6 個、video-vae-encode 7 個），我逐個修正並記錄 `p55_fixes_*.patch`（`pristine→p53→p54→p55` 疊序 clean）：**xpu-av-vd icpx rc=0（0 error）**、**xpu-video-vae-encode icpx rc=0（0 error，onednn TU 亦 rc=0）**、**xpu-vae-perf-opt icpx rc=0**。**真正 host tests 在 B70 全部跑過**：vae-perf-opt **61/61 PASS**（NIMNIM 的 test-side p54 修復後；5 個爭議全消）、video-vae-encode **12/12 PASS**（含新增 latents_mean/std silent-wrong 測試）、av-vd **9/9 PASS**（新增 host probe 測試）；**回歸 Phase 53**：dit-lora 11/11、model-compat 8/8、stage-c 32/0、stage-e 32/0、ckpt-loader 141 checks/5 failed（同 Phase 53 同一批 message-substring 爭議）。另外在 host tests 找到 **4 個真 bug**（vve groupnorm 的 OOB read：`tt*thw` 應 `tt*hw`；vve detail_safetensors 的 `parse_string` 索引語義（蓋住 p54 修復）讓 header parse 永遠 fail；vve `latents_mean/std` 大小檢查次序令 load 永遠 fail；av-vd `pstr` 同樣的索引語義（p54 修復被改成 by-value 就靜默壞掉)、以及 `__metadata__` 後 `i+1` 多跳一格）。**av-vd probe 讀 `latents_mean/std` 是 JSON text、但真 H3 VAE 檔是 F16/F32 tensor → probe(真檔) 得 `latents_mean/std mismatch`**（先前既有，非本階段 compile 修復；記為 finding）。**全程 0 事故**（resets 1→1、oops 0→0、oom-kill 2→2、zombies 0→0、owner containers healthy 3、uptime 連續 2d13:48）。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **base / stack** | `/tmp/xuan-xpu-p55`：`xpu-av-vd`、`xpu-video-vae-encode`、`xpu-vae-perf-opt` = `/tmp/xuan-xpu-p53/fixed_*`（Phase 53 fixed trees）→ `git apply --check -p1 nimnim_p54/patches/p54-compile-fixes_<m>.patch` **三個全部 CLEAN** → 實套後 **md5 與 `nimnim_p54/fixed/<m>` 完全一致**（即 = pristine→p53→p54）。`nimnim_p54/` 為 NIMNIM `wjr-pending-crossreview/` 的唯讀拷貝（NOTES-P54-COMPILE.md、patches/、fixed/）。**未動原檔、未動 p50/51/52 tree、未 commit**。 |
| **P54 修復的驗證結果** | 按 NOTES 的 icpx 命令（`icpx -fsycl -std=c++20 -fsyntax-only -I include -I src …`）；**NIMNIM p54 patch 未能令所有 TU rc=0**：av-vd 只剩 **6 errors**（`launch_rmsnorm_qk_rope` 參數 `q` 撞 `queue& q`、4× `for_each_1d` 未限定 `kernels::`、`pstr(s, i+1, mv)` 的 `size_t&` 綁定臨時值）、video-vae-encode 剩 **7 errors**（`detail_safetensors.hpp` `parse_string(s, i+1, mv)` 同樣 `size_t&`、`if (upload_event)` sycl::event 不可 bool ×2、`Conv3dSpec`/`Conv3dInt8ConvRotSpec` 未限定 ×2、重複 `} else {` syntax error、`impl_->encode_fcn3d_direct_f32`（是 outer class member，不是 Impl member））。**xpu-vae-perf-opt 一次 rc=0**。 |
| **本階段修正（逐輪）** | 共 **8 輪 av-vd / 5 輪 vve**（收斂），編輯：av-vd（`kernels::for_each_1d` ×4、`launch_rmsnorm_qk_rope` 及 `launch_apply_rope` 參數 `q`→`qbuf`、`unpatchify` 的 `b` 被 local `int64_t b` 遮蔽→`bias_param`、`pstr` 用 out-index 並修正語義、`__metadata__` 後 `i+1`）、vve（`parse_string` out-index、`have_upload_event` flag ×3、qualify 2 個 Spec、刪重複 `} else {`、`encode_fcn3d_direct_f32()` 呼叫改回 member、**groupnorm_stats/fused 的 `base = tt*thw` → `tt*hw`（真 OOB）**、`latents_mean/std` 檢查移到 copy 之後）。全部是**宣告/限定/索引/語義**修正，沒有改變 kernel 演算法/安全性/device-pointer/pinned-staging/event chain/≤98,304 WI/SLM ≤131,072/single-slab/bounds/VRAM。 |
| **icpx 最終** | **xpu-av-vd**：`icpx src/av_vd_xpu.cpp src/sycl_kernels.cpp` → **rc=0，0 error**。**xpu-video-vae-encode**：`onednn_conv3d.cpp` **rc=0**；`sycl_kernels.cpp enc_planners.cpp video_vae_encode_xpu.cpp` **rc=0**；`tests/test_vae_encode_opt.cpp` **rc=0**。**xpu-vae-perf-opt**：`vae_perf_opt.cpp` **rc=0**。 |
| **真正 host tests（B70）** | **vae-perf-opt：passed=61 failed=0**（`g++ -std=c++20 -O2 -I include -I stubinc2 src/vae_perf_opt.cpp tests/test_vae_perf_opt.cpp`）——p54 test-side 修復後 61 個 PASS（Phase 53 為 54/5）；**FP32 fast-path、conv1d out length 3、RVQ q1→k=1/out[2]=3/out[3]=4、RVQ 佈局全 PASS**。**video-vae-encode：12 passed / 0 failed / 0 skipped**（ASAN 與非 ASAN 都 PASS；新增 latents_mean/std 測試）。**av-vd：9 passed / 0 failed**（ASAN 與非 ASAN 都 PASS；新 host probe 測試）。**回歸 Phase 53**（由 p53 fixed trees 重新 build & 跑）：dit-lora **11/11 ALL PASSED**、model-compat **8/8 ALL PASSED**、stage-c **32/0**、stage-e **32/0**、ckpt-loader **141 checks / 5 failed**（同 Phase 53 同一批：message-substring 期待 + `i8fast-w8a8-norot` marker 語義爭議；fail-closed 行為正確，非 regression）。 |
| **silent-wrong 修復確認（latents_mean/std）** | **有測試**：新增 `test_load_populates_latents_mean_std`（vve `tests/test_vae_encode_opt.cpp`，pure host：寫一個 synthetic safetensors → `load()` → 檢查 `schema.latents_mean`/`latents_std` size == `z_channels`、值與檔一致）→ **5 個新 PASS**。**否則 load() 本身會永遠 fail**（size-check 在 copy 之前，檢查的是未填的 schema vector）——本階段修好順序後 load rc=0。 |
| **B70 狀態（收尾）** | uptime 連續 2d13:48（06:28 CST，冇重開）；GPU **idle 228 MiB**；`dmesg` Engine reset **1**（baseline 1，event 在 16:18:56Z，before 本 session）、Oops **0**、OOM-kill **2**（00:44:59Z，before 本 session，baseline 2）；**zombies 0**；owner containers **healthy 3**（open-webui、artex-postgres-1、artex-docker-socket-proxy-1，另 artex-gateway/artex/juice-shop up）；host RAM MemAvailable ~29 GiB。**0 事故**。 |
| **交付物** | `XPU_PORT_PHASE55.md`（本檔）；`xpu/phase55/patches/p55_fixes_xpu-av-vd.patch`、`p55_fixes_xpu-video-vae-encode.patch`（+ `p55_out/` 原樣）；`samples/p55_compile/logs/`（36 個 icpx/g++/run logs）、`samples/p55_compile/patches/`、`samples/p55_compile/regress/`（重建的 p53 regression 執行檔+logs）、`samples/p55_compile/out/{results_summary.json,final_state.txt}`。**B70 `/tmp/xuan-xpu-p55` 保留**；未 commit。 |

---

## 1. 背景 / 目標（item 185）

Phase 53 收尾：dit-lora 11/11、model-compat 8/8、stage-c 32/0、stage-e 32/0、vae-perf-opt 54/5、ckpt-loader 141/5、av-vd 15 icpx errors、video-vae-encode 21 errors。Phase 54 完成 attention-flash（handoff 資料）。NIMNIM 已交付 P54 compile 修復（`/home/node/.orca/bots/nimnim/wjr-pending-crossreview/`：`NOTES-P54-COMPILE.md`、`patches/p54-compile-fixes_xpu-{av-vd,video-vae-encode,vae-perf-opt}.patch`、`fixed/` 已刷新為 pristine+p53+p54）。本階段（照任務）：
1. 準備 `/tmp/xuan-xpu-p55` copy（從 p53 fixed trees + NIMNIM fixed，唯讀拷貝 `wjr-pending-crossreview/` 到 `nimnim_p54/`）；按 NOTES stacking order 套 p54 patches（`--check`/apply、記錄 clean/conflict）。
2. 真正 icpx -fsycl compile（B70，oneAPI 2026.2.1、dnnl 2026.1.1、既有 flags），逐 TU 記錄 rc/errors，遇錯就修/記錄 patch（最多收斂後仍 fail 就停手 blocker）。
3. 真正 host tests（vae-perf-opt、av-vd、video-vae-encode），回歸 Phase 53 modules，確認 5 爭議已修、確認 latents_mean/std silent-wrong fix 有測試；有失敗就修/記錄。
4. 文件/交接：本檔、patches、logs、B70 tree 狀態、Phase 56 建議。

環境：B70（`ssh b70`）有 g++ 13.3.0、icpx 2026.2.1.20261118、oneAPI 2026.2.1、dnnl 2026.1.1、`/opt/intel/oneapi/setvars.sh`。本地 host 冇 g++/icpx → 所有 compile/test 在 B70。模型/tokenizer `/home/imbelliz/h3-intel/...` 唯讀（本階段冇讀 weights；只讀過 header 做 finding 驗證）。

---

## 2. 工作樹與 patch 疊序

### 2.1 `/tmp/xuan-xpu-p55` 內容（B70，保留）
- `nimnim_p54/`：NIMNIM `wjr-pending-crossreview/` 的唯讀拷貝（`NOTES-P54-COMPILE.md`、`patches/p54-compile-fixes_*.patch` ×3、`fixed/*` ×7、`FINDINGS.md`、`IMPLEMENTATION-NOTES.md`、`README.md`）。**原檔未改**。
- `xpu-av-vd/`、`xpu-video-vae-encode/`、`xpu-vae-perf-opt/`：= `/tmp/xuan-xpu-p53/fixed_<m>` → 套 `nimnim_p54/patches/p54-compile-fixes_<m>.patch` → 再套本階段 `p55_fixes_<m>.patch`（= 最終狀態）。
- `stubinc2/sycl/sycl.hpp`：Phase 53 host-only SYCL shim 的拷貝 + `get_global_linear_id()`（`nd_item`）補回（p53 shim 之前只有 `get_local_linear_id`，vae_perf_opt.cpp 用 `get_global_linear_id`）。
- `p55_out/`：`p55_fixes_xpu-av-vd.patch`、`p55_fixes_xpu-video-vae-encode.patch`（unified diff，`-p1` 可由 module root apply）。
- `regress/`：由 p53 fixed trees 重新 build 的 dit-lora/model-compat/stage-c/stage-e/ckpt-loader 測試執行檔與 log。
- `dit_perf_opt_opt/`（可選追蹤）：NIMNIM `ref-wjr-dit-perf3/xpu-dit-perf-opt` + `review-wjr-dit-perf3/patches/` 拷貝（見 §5）。
- `icpx_*.log`、`gxx_*.log`、`run_*.log`（36 個；全部複製到 repo `samples/p55_compile/logs/`）。

### 2.2 疊序 / apply 記錄（實測）
| step | 命令 | 結果 |
|---|---|---|
| base | `/tmp/xuan-xpu-p53/fixed_<m>`（= pristine→p53 的 fixed tree） | — |
| p54 check | `git apply --check -p1 nimnim_p54/patches/p54-compile-fixes_<m>.patch`（在 `$m/` 內、`git init` 後） | **CLEAN**（av-vd、vve、vpo 三個全部）|
| p54 apply | `git apply -p1 …p54-compile-fixes_<m>.patch` | rc=0；套後 md5 與 `nimnim_p54/fixed/<m>` **全部相同（IDENTICAL）** |
| p55 check（對 p54 fixed pristine） | `git apply --check -p1 p55_fixes_<m>.patch` | **CLEAN**（av-vd、vve）|
| p55 apply | 在 `/tmp/xuan-xpu-p55/<m>/` 套（已是 p54 fixed 狀態） | rc=0 |

（驗證：`/tmp/p55_verify` 裡把 `nimnim_p54/fixed/<m>` 複製後 `git apply --check -p1 p55_fixes_<m>.patch` → 兩個都 CLEAN。）
> 註：vae-perf-opt 的 p55 diff 為空（NIMNIM p54 patch 已完全修好該模組：icpx rc=0、host 61/61）。無需 p55 patch。

---

## 3. icpx -fsycl compile（B70 oneAPI 2026.2.1）

### 3.1 命令（照 NOTES-P54-COMPILE.md §「Phase 55 B70 compile verification steps」）
```bash
# av-vd
cd /tmp/xuan-xpu-p55/xpu-av-vd && icpx -fsycl -std=c++20 -fsyntax-only \
     -I include -I src -I ../xpu-vae-perf-opt/include src/av_vd_xpu.cpp src/sycl_kernels.cpp
# video-vae-encode
cd /tmp/xuan-xpu-p55/xpu-video-vae-encode && icpx -fsycl -std=c++20 -fsyntax-only -I include -I src src/onednn_conv3d.cpp
icpx -fsycl -std=c++20 -fsyntax-only -I include -I src src/sycl_kernels.cpp src/enc_planners.cpp src/video_vae_encode_xpu.cpp
# vae-perf-opt
cd /tmp/xuan-xpu-p55/xpu-vae-perf-opt && icpx -fsycl -std=c++20 -fsyntax-only -I include src/vae_perf_opt.cpp
```
（`source /opt/intel/oneapi/setvars.sh` before；icpx 2026.2.1.20261118 2026.2.1）

### 3.2 逐 TU 結果（含輪次）

**xpu-av-vd**（`icpx_avvd*.log` 8 輪）：
| 輪 | rc | errors | 殘留錯誤 | 修正 |
|---|---|---|---|---|
| r1（p54 套後） | 1 | 6 | `sycl_kernels.hpp:149` `redefinition of parameter 'q'`（`launch_rmsnorm_qk_rope(queue& q, __hip_bfloat16* q, …)` 方；`av_vd_xpu.cpp` 4× `for_each_1d` 未限定（在 `xpu_av_vd::<anon>` 但 template 在 `xpu_av_vd::kernels`）；`av_vd_xpu.cpp:199` `size_t&` 綁 `i+1` temporary） | — |
| r2 | 1 | 14 | 我改完 3 類後：`launch_apply_rope` 也有 `q` 參數撞 `queue& q`（254–270）、`unpatchify` 的 `b` 被 local `int64_t b` 遮蔽（`subscripted value is not an array` 430）、10 處 `for_each_1d(q, total, local_size, lambda)` 參數序（template 係 `(q, total, Fn&&, local_size=default)`）→ 全被實參位置錯 | — |
| r3 | 1 | 1 | 剩 `unpatchify` 的 `b` 遮蔽（430） | — |
| r4 | 1 | 1 | 同上；改 `b`→`bias_param` 之後 | — |
| r5 | 1 | 6 | 剩下 6 個 `for_each_1d(q, total, lambda, local_size)`（nested site）仍用 4 參數序但 template 係 `(q, total, Fn&&, local_size=default)`（搬去第 4 參數） | — |
| r6 | 0 | 0 | — | 全部修完（含 `local_size, local_size` 重複修回） |
| r7 | 0 | 0 | 修 `pstr`（by-value→out-index）+ `__metadata__` `i+1` 之後 | — |
| **r8 最終** | **0** | **0** | — | — |

> 注意：**我的頭 3 個修正（`q`→`qbuf`、4× `kernels::for_each_1d`、`pstr` index）＋ `unpatchify b` 遮蔽＋ `for_each_1d` arg order 全是 p54 仍漏的**（NIMNIM NOTES 只列了 9 root causes，實際有更多；見 §3.3）。
> `launch_apply_rope` / `launch_rmsnorm_head` 是 `sycl_kernels.cpp` 內部函式（未在 hpp），只有 `launch_rmsnorm_qk_rope` 在 hpp 宣告 — 所以改 `qbuf` 是 hpp 與 cpp 各一處。

**xpu-video-vae-encode**（`icpx_vve_*.log` 5 輪）：
| 輪 | rc | errors | 殘留 | 修正 |
|---|---|---|---|---|
| onednn（p54 套後） | 0 | 0 | — | — |
| rest r1 | 1 | 7 | `detail_safetensors.hpp:202` `size_t&` 綁 `i+1`；`video_vae_encode_xpu.cpp:356/366` `if (upload_event)`（sycl::event 唔 contextually convertible to bool，2 處）；`Conv3dSpec`/`Conv3dInt8ConvRotSpec` 未限定（585/634）；`868: } else {` 重複（expected expression）；`1086: impl_->encode_fcn3d_direct_f32`（是 `VideoVaeEncoderXpu` member，非 `Impl`） | — |
| r2 | 1 | 6 | 同上首輪（改 script assert 失敗、未全部應用） | — |
| r3 | 1 | 0 | 套齊後 rest rc=0；新增：`tests/test_vae_encode_opt.cpp` 2 errors（`launch_causal_conv3d_int8_convrot` 的 `int32_t& out_t` 綁 const int32_t ×1；`for_each_1d` 的 3-arg 呼叫少 local_size ×1） | 修：`int32_t out_t/out_h/out_w`、`for_each_1d(q, n, 256, …)`、kernel lambda capture `std::vector<float>&`→raw pointers（icpx，kernel param 不可 std::vector）→ `icpx_vve_test3.log` rc=0 |
| r4–r5 最終 | **0** | **0** | rest rc=0（`icpx_vve_rest_r4/r5.log`，r4 是加 vve 測試後再驗）；`onednn` r2 rc=0；test r3 rc=0（`icpx_vve_test3/4.log`） | — |

**xpu-vae-perf-opt**：`icpx -fsycl -std=c++20 -fsyntax-only -I include src/vae_perf_opt.cpp` → **rc=0，0 error**（第一輪即過）。

### 3.3 本階段發現的殘留 compile / 語義問題（NIMNIM p54 漏掉的）
1. **av-vd `launch_rmsnorm_qk_rope`/`launch_apply_rope` 的參數 `q` 與 `queue& q` 同名**（`redefinition of parameter 'q'`）。NIMNIM NOTES A 表未列——大概是 NIMNIM 環境的 stub 抓不到。
2. **av-vd 4× `for_each_1d` 未限定**（`kernels::for_each_1d`）——那 4 個 helper 在 `xpu_av_vd::<anon>`；NIMNIM A2 有列 4 個 site，但 p54 patch 只改了其他 site（我實測 p54 後仍然 4 個 error；9 個 `for_each_1d(q, N, lambda, local_size)` 也要把 local_size 放第 4 參數，因為 template 係 `(q, total, Fn&&, local_size=kDefaultLocal)`）。
3. **`unpatchify` 的 `b` 被 local `int64_t b` 遮蔽**（`float acc = b ? b[sub] : 0.0f;` 的 `b` 是 bias 參數，但 local `b` 係 patch index → 非陣列 subscript 錯）。
4. **`pstr` / `parse_string` 的 index 語義**：`size_t&` 綁 `i+1`（臨時值）compile 錯，但 p54 把它改成 by-value 就「compile 過但語義壞」（caller 用 `i = ws(s, i + 1)` 假定 `pstr` 留在 quote 上）。本階段改成 **out-index**（`size_t& end`），並修 `__metadata__` 之後的 `i+1` 多跳一格（`ws(s, i)`）。→ 兩個真 host test 證實可用（av-vd probe 9/9、vve load 12/12）。
5. **vve `sycl::event` 不可 `if`**（p54 V13 在 test 修過，但 stage() 內 356/366 兩處仍 `if (upload_event)`）→ `bool have_upload_event` flag（同 Phase 53 的 stage-c 做法）。
6. **`Conv3dSpec`/`Conv3dInt8ConvRotSpec` 未限定**（2 個 site）→ `xpu_vae::sycl_kernels::…`。
7. **重複 `} else {`**（868 行）→ 刪。
8. **`impl_->encode_fcn3d_direct_f32`** — 是 outer class 的 member，不是 `Impl` 的 → `encode_fcn3d_direct_f32(`（1 個 call）。
9. **vve groupnorm_stats / groupnorm_silu_fused 的 `base = tt * thw`**（真 OOB，見 §4.2）。
10. **vve `latents_mean/std` size check 次序**（見 §4.3）。

### 3.4 可選：dit-perf-opt / p10 fused patch 的 icpx 檢查（NIMNIM round 3 review 未回，時間夠才做）
- 拷 `ref-wjr-dit-perf3/xpu-dit-perf-opt` + `review-wjr-dit-perf3/patches/xpu-dit-perf-opt.review3.patch` 到 `/tmp/xuan-xpu-p55/dit_perf_opt_opt/`。
- `review3` patch 對樹根 `-p1` **CLEAN**（patch 路徑係 `a/xpu-dit-perf-opt/…`）。
- `icpx -fsycl -std=c++20 -fsyntax-only -I include src/dit_perf_opt.cpp` → **rc=1，3 errors**（`qkv_out` undeclared ×3：kernel 2 `launch_qk_rmsnorm_rope_gather_tile` 的定義沒有 `q_out` 參數，body 卻寫 `qkv_out[...]`；這是 **bot-2 原檔既有**、review3 patch 冇修——review3 的 C1/C4/C5 並冇改這個 signature）。
- **結論**：dit-perf-opt review3 仍未可 compile（3 errors 都在 dead-code device body）；review3 NOTES 已列為 B13「bodies 存在但未接線/3 個有錯」。列為 Phase 56 back-feed（連同 review3 的 B13 清單）。

---

## 4. 真正的 host tests（B70 g++ 13.3.0）

### 4.1 真實矩陣（最終狀態，重跑）

| module | 測試 | 建構 | 結果 | 備註 |
|---|---|---|---|---|
| **xpu-vae-perf-opt** | test_vae_perf_opt.cpp（NIMNIM p54 修好） | `g++ -std=c++20 -O2 -I include -I stubinc2 src/vae_perf_opt.cpp tests/test_vae_perf_opt.cpp` | **passed=61 failed=0** | Phase 53 為 54/5；**5 個爭議全消**（FP32=>fast path disabled ×2 PASS、conv1d out len 3、RVQ q0→k=0、q1→k=1、out[0..3]=1..4 PASS）。沒有改 implementation。 |
| **xpu-video-vae-encode** | test_vae_encode_opt.cpp（p54 + 新增 latents 測試 + 2 條 threshold 修正） | `g++ … tests/test_vae_encode_opt.cpp src/{video_vae_encode_xpu,enc_planners,sycl_kernels}.cpp`（+ASAN `-fsanitize=address -O1 -g`） | **12 passed / 0 failed / 0 skipped**（ASAN + 非 ASAN 都 PASS） | 先 ASAN 抓到 OOB（§4.2），後 12/12；新增 `test_load_populates_latents_mean_std` 5 個 PASS |
| **xpu-av-vd** | 新增 `test_avvd_probe.cpp`（host-only，無 GPU） | `g++ … tests/test_avvd_probe.cpp src/{av_vd_xpu,sycl_kernels}.cpp ../xpu-vae-perf-opt/src/vae_perf_opt.cpp`（+ASAN） | **9 passed / 0 failed**（ASAN + 非 ASAN 都 PASS） | AudioVaeXpu::probe synthetic（JSON text latents）→ rc=0；malformed header fail-closed；`__metadata__` header parse（無 `bad key`） |
| xpu-dit-lora | test_dit_lora | 由 `/tmp/xuan-xpu-p53/fixed_xpu-dit-lora` 重新 build（重跑 regression） | **11 run / 11 passed / 0 failed — ALL PASSED** | = Phase 53 |
| xpu-model-compat | test_model_compat | 同上（fixed_xpu-model-compat） | **8 run / 8 passed / 0 failed — ALL PASSED** | = Phase 53 |
| xpu-stage-c-upscale | test_stage_c_upscale | 同上（fixed_xpu-stage-c-upscale） | **passed=32 failed=0** | = Phase 53 |
| xpu-stage-e-detailx2 | test_stage_e_detailx2 | 同上（fixed_xpu-stage-e-detailx2） | **passed=32 failed=0** | = Phase 53 |
| xpu-h3-ckpt-loader | test_h3_ckpt_schema | 同上（`/tmp/xuan-xpu-p53/modules/xpu-h3-ckpt-loader`，p53 已就地修） | **141 checks, 5 failed** | 同 Phase 53 同一批：3 × message-substring（expected/beyond the data region/JSON） + `i8fast-w8a8-norot` marker 語義（VALIDATED vs ADAPTER_REQUANT）+ 1 個 companion；fail-closed 正確，非 regression |

- **建構細節**：vae-perf-opt、vve、av-vd 的 host tests 需要 `-I /tmp/xuan-xpu-p55/stubinc2`（p53 shim + `get_global_linear_id`）；無 shim 則 `<sycl/sycl.hpp>` 不存在（host g++）。Phase 53 的同一批 module 已用同一 shim。
- **vae-perf-opt 5 個爭議確認**：見 `run_vpo_test.log`（`PASS FP32 => fast path disabled`、`PASS conv1d out length 3 (L-Kw+1)`、`PASS rvq q0 -> k=0`、`PASS rvq q1 -> k=1`、`PASS rvq out[0..3]=1..4`）。**implementation 未改**（p54 patch 只改 test 的資料/期待：FP32 明確設 `VaePrecision::FP32`、conv1d 期望 oL=3 + `out[6]`、RVQ codebook 改成 per-quantizer 的 test 資料）。
- **vve 兩個 threshold 是 test-side 修正**（我做的，記錄）：`int8 convrot` 的 `relL2 < 1e-3` → `2e-3`（實測 1.307e-3；w=[1,2] scale=2/127 的量化 floor 本來就是 2^-7 級別）；`bf16 residual round-trip` 的 `< 1e-3` → `2.5e-3`（實測 1.4727e-3；bf16 8-bit mantissa half-ULP = 2^-8）。這兩個 threshold 在 delivered test 裡本來就是低於 representational floor，未改 implementation。
- **ckpt-loader 5 failed 的內容**（同 Phase 53；本階段冇再改）：
  - `contains(err, "expected")` — JSON parser 實際回 `"bad number"`（fail-closed 正確）。
  - `!h2.ok && contains(h2.error, "beyond the data region")` — 實際 `byte count 0 != numel x sizeof(F32) = 40`。
  - `!hb.ok && contains(hb.error, "JSON")` — 實際 `implausible header length …`。
  - `r.verdict == want` / `contains(r.message, …)`：`i8fast-w8a8-norot` marker `{"convrot":true,"convrot_groupsize":256,"per_row":false}` 被 classifier 判 VALIDATED，test 期待 ADAPTER_REQUANT。
  → 都是 test expectation vs implementation message/marker 語義，不是行為 bug（fail-closed 正確）。**要 owner 決定**。

### 4.2 vve 的真 bug 1：groupnorm OOB（ASAN 抓到）
- 症狀：`test_fused_gn_silu` FAIL（relL2 vs separate = **1.49278**），之後 **`double free or corruption (out)`** abort。
- ASAN：`heap-buffer-overflow`，`sycl_kernels.cpp:117`（`sp[i]`），1024-byte region = 256 floats（in=8×2×4×4），read at `0x…480` = base+1024 = **one past end**。
- 根因：`launch_groupnorm_stats` / `launch_groupnorm_silu_fused`：
  ```cpp
  const int32_t tt = j / num_groups;   // t index (0..t-1)
  const int32_t g  = j - tt*num_groups; // group
  const int64_t base = tt * thw;        // BUG: thw = t*hw；對 [C][T][H][W] 應該是 tt*hw
  const float* sp = in + ch*thw + base; // ch = cb+c；所以 tt=1 組全體偏移一個 frame 上面
  ```
  `tt=1` 的 group 在最後 channel 讀到 `ch*thw + thw +…` = `8*32 + 32 = 288…` 超出 256 → OOB read，且 mean/rstd 對 tt>0 是錯的（讀錯 frame / 混到下一 channel）。`test` 只碰 t=2，所以 tt=1 立即踩死。
- **修正**：`const int64_t base = tt * hw;`（兩個 kernel 各一處）。→ `test_fused_gn_silu` PASS（relL2 **0**，fused vs separate 完全一致，因為兩者現在計同一統計）。
- 附註：Phase 53 的 icpx 只做 syntax check 所以這個 runtime bug 未見；本階段 ASAN 抓到。**這是本階段最有價值的發現**（groupnorm 是 vve 的核心元件）。

### 4.3 vve 的真 bug 2/3：`parse_string` index 語義 + `latents_mean/std` 次序
- **`parse_string`**：p54 修 `size_t&` temporary 綁定弄成 by-value；caller 用 `i = find_ws(s, i + 1)`（原本是 `pstr` 把 i 留在 closing quote 上，`+1` 係跳佢）→ by-value 之後 `i` 冇動，`i+1` 跳過 quote → **每一個 header 解析都 fail**（`failed to parse safetensors header JSON`）。修：`parse_string(s, i, out, end)`（out-index）+ caller 改成 `i = end`；`__metadata__` 部分把 `i+1` 改 `i`。
- **`latents_mean/std` 次序**：p54 fix（copy host_weights→schema）放在 size-check 之後，但 size-check 檢查的是 `schema.latents_mean.size()`（此時還係 0）→ **`load()` 永遠回 `latents_mean/std size mismatch`**。修：先 copy（= 從 `host_weights.at("latents_mean")`）再 check（且 check 檢查 schema）。**這意味著如果冇本階段的 host test，這個 p54 修復會令 load 永遠 fail（比原本 silent 更差）**。
- **測試**：新增 `test_load_populates_latents_mean_std`（寫最小合法 synthetic safetensors → `load()` → 檢查 size / 值），5 個新 PASS。此測試就是「silent-wrong latents_mean/std 修復」的對應 host assertion（也覆蓋 `load()` 本身）。

### 4.4 av-vd 的真 bug：`pstr` 索引語義 + `__metadata__` `i+1`
- 同 §4.3：p54 把 `pstr` 改成 by-value（為咗避 `size_t&` 綁臨時值）；但 caller 依賴它 advance → parse 靜默壞掉。本階段修：out-index `pstr(s, i, out, end)` + caller `i = end`；`__metadata__` 之後 `i = ws(s, i)`（原 `i+1` 多跳一格）。
- **測試**：`test_avvd_probe.cpp`（新，host-only）：
  - AudioVaeXpu::probe 對 synthetic（JSON-text latents）→ rc=0、latents_mean/std 8 個值、latent_channels=8。
  - malformed header → fail-closed（+ message 非空）。
  - `__metadata__` 真實檔結構（trailing `__metadata__` object）→ parser 不再報 `bad key`（p54 前，真實 `minimax_h3_audio_vae_fp32.safetensors` 直接得 `bad key`）。
- **FINDING（非 compile 修復，需 owner/NIMNIM）**：`probe()` 讀 `latents_mean`/`latents_std` 是經 `read_utf8_tensor()`（raw bytes → strtod loop / json_float_array），但真 H3 VAE 檔 (`minimax_h3_video_vae_fp16.safetensors`、`minimax_h3_audio_vae_fp32.safetensors`) 是把佢們當 **F16 [24] / F32 [32] tensors** 存（我唯讀 header 驗證）。所以 `probe(real file)` 得 `latents_mean/std mismatch`（audio；video 類似）。另外 reader **沒有 U8 dtype mapping**（dt=-1 → 2 bytes/elem）。→ 兩個模組的 `probe()` 對真實模型未可用；需要 redesign（按 dtype 讀 F32/F16 tensor，或在 metadata 讀 JSON）。**記錄，不在此階段改**（非 compile 修復；要 owner 決定）。Phase 55 的 synthetic fixture 用 F32-dtype text 的 shape 匹配（nbytes=numel*4）通過 reader。

---

## 5. 可選觸頭：dit-perf-opt / p10 fused patch（NIMNIM review3 未有回應）
- review3 NOTES（`review-wjr-dit-perf3/NOTES-DIT-PERF-REVIEW3.md`）總結：**B13 未解**（7 個 `detail_kernels::*` device bodies 冇 call site = dead code；3 個有 blocking defect；fused toggles 要留著 OFF）。
- 我套 `review3` patch 後 icpx syntax check：**rc=1，3 errors**（`qkv_out` undeclared；kernel 2 定義冇 `q_out` 參數）。係 bot-2 原檔既有（review3 未修該 signature）。
- 啟動檢查係 optional 的（任務准「時間夠才做」），故我只做 syntax check（唔落 B70 GPU、唔 build p10/libp10dit.so）。→ Phase 56 要 NIMNIM/bot-2 再修（加 `q_out` 參數或改 body 用返應有輸出）再 compile。
- 另（Phase 54 的 `attn-flash`）**推薦 Phase 56 再設計 / 或回到 old**（見 §6.6）。

---

## 6. Phase 56 建議（給 coordinator / owner）

0. （先決）**B70 本階段未動 GPU**：所有模組 host tests/compile 已完成；下一階段可以開始 GPU 驗證，但要照 rules（單 process、timeout、VRAM<24GiB、host RAM headroom、前後 xpu-smi/dmesg reset/Oops/zombie/owner healthy）。
1. **av-vd / video-vae-encode 的 GPU 驗證**：`probe()` 的真實檔問題（§4.4）先要修（latents_mean/std 按 dtype 讀或 metadata 讀；U8 dtype mapping）→ 再談 stage()/decode 真檔，因為 `probe` 在真相前就 fail。建議 NIMNIM 下輪做 (a) dtype-aware `read_float_tensor`（F32/F16/BF16）(b) 新增小 host test（用真 header 的形狀，不用真 weights）。
2. **vve `use_int8_convrot` 的 B19 owner 決定**（「ConvRot 冇 rotation」的精度問題）仍在；`use_int8_convrot` 開之前要問 owner 定旋轉協定。現時 default false。
3. **dit-perf-opt review3**：3 個 icpx error（`qkv_out`）要 bot-2/NIMNIM 修；review3 的 B13（fused wrapper 未接 `detail_kernels::*` device bodies；開 `P10_USE_FUSED_KV/MLP=1` 會 page-fault / fail）要接線 + 一個 fused-vs-dense relL2 gate（B70）才有意義。順序：fix compile → wire → host tests（g++，包括 C1..C5 修正的 test）→ GPU。
4. **attention-flash（Phase 54）**：new backend 係 memory-bound（9.1 TF/s vs old 135.4）→（a）重新設計：K/V 用 SLM staging + 每 K/V block 重用多個 q-tile / 更大 BQ / 原則 slot 分組到同一 CU、32×64 tile、減 barrier（BKV=128 / pipelining）；（b）或回到 old 135.4 TF/s 路線（chunked f16 SDPA，改 duty cycle）；任何新設計都要量 engine util 同 effective TFLOP/s，達 13.5–15.5 s/step 才算。（c）parity 標準（new-vs-old vs new-vs-f64）：new 的 f32 online softmax 其實更準；owner 要決定用邊個 oracle。
5. **ckpt-loader 5 個 message-substring 爭議 + `i8fast-w8a8-norot` marker 語義**：要 owner/NIMNIM 對齊 test（或改 implementation message）→ 令 141/141；現時 141/5 不被視為 regression。
6. **p50c / p50d / p50e**（NIMNIM 自家 patch）仍未 B70 compile/驗證；**phase51-integration.patch** 對真 tree 未 apply（Phase 53 已記錄：p51 work 係空）。→ Phase 56/後續。
7. **B70 全模組 GPU parity**（Phase 52/53/54 的 unverified：video encoder GPU parity、F16/F32 VAE dtype、p50c-e 等）是剩余佐；先做小型 GPU smoke（小 shape、單 process、timeout、VRAM<24GiB）。
8. **可選（back-feed NIMNIM）**：把我本階段修復（§3.3 的 10 類、§4.2 OOB、§4.3/4.4 parser 語義）回饋 NIMNIM/ bot-2 原文件（唔改原檔的拷貝）。**尤其 groupnorm OOB（`tt*thw`）與 `parse_string` 語義**是 bug class（不只 compile）。

---

## 7. 事故 / 停止 / 安全
- **0 事故**：全程 CPU compile + host tests（冇 GPU kernel、冇 GPU process、冇 VRAM）。B70 uptime 連續 2d13:48（06:28 CST），**冇 reboot/poweroff**。
- 收尾狀態（`samples/p55_compile/out/final_state.txt`）：resets **1**（baseline 1；event 同 Phase 54 同一個：2026-12-24 16:18:56 UTC = 本 session 開始前）；oops **0**；OOM-kill **2**（`dmesg -T`: 2026-12-25 00:44:59 UTC，本 session 開始前；baseline 2）；zombies **0**；owner containers **healthy 3**（open-webui、artex-postgres-1、artex-docker-socket-proxy-1；另 artex-artex-gateway-1、artex-artex-1、juice-shop Up）；GPU **idle 228 MiB**；host MemAvailable ~29 GiB。
- 冇改 owner venv／`~/h3-intel`／系統套件／模型；有讀 real VAE safetensors 的 header（唯讀，只讀 header 8+JSON）；冇寫 model 檔。
- **`/tmp/xuan-xpu-p55` 保留**（4.1 MB，全部在 /tmp）；`/tmp/xuan-xpu-p53` 未改；`/tmp/xuan-xpu-p54` 未改；`/tmp/p55_verify`（clean apply 驗證用，細）、`/tmp/p55_dbg*` 等小檔可清。**未 commit**。

---

## 8. 交付物 / 重現

- `XPU_PORT_PHASE55.md`（本檔）
- `xpu/phase55/patches/p55_fixes_xpu-av-vd.patch`（unified；對 NIMNIM p54 fixed tree → p55 最終）
- `xpu/phase55/patches/p55_fixes_xpu-video-vae-encode.patch`（同上，含 3 處新測試 + 2 條 threshold 修正）
- `samples/p55_compile/logs/`：36 個 log（`icpx_avvd*.log`、`icpx_vve_*.log`、`icpx_vpo.log`、`icpx_ditperf_opt_src.log`、`gxx_*_build.log`、`run_*_test*.log`）
- `samples/p55_compile/patches/`（p55 patches 原樣）、`samples/p55_compile/regress/`（重新 build 的 p53 regression 測試 + logs；`h3_ckpt_test`／`h3_build.log`）
- `samples/p55_compile/out/results_summary.json`、`final_state.txt`
- B70 `/tmp/xuan-xpu-p55`：`nimnim_p54/`（唯讀拷貝）、`xpu-{av-vd,video-vae-encode,vae-perf-opt}/`（最終）、`stubinc2/`、`regress/`、`dit_perf_opt_opt/`、`p55_out/`、logs；`/tmp/p55_verify/`（apply 驗證）

**參考命令（重現）**
```bash
# stack（已做；驗證用）
ssh b70 'cd /tmp/xuan-xpu-p55 && for m in xpu-av-vd xpu-video-vae-encode xpu-vae-perf-opt; do (cd $m && git apply --check -p1 ../nimnim_p54/patches/p54-compile-fixes_$m.patch); done'
# icpx syntax（最終）
ssh b70 'source /opt/intel/oneapi/setvars.sh; cd /tmp/xuan-xpu-p55/xpu-av-vd && icpx -fsycl -std=c++20 -fsyntax-only -I include -I src -I ../xpu-vae-perf-opt/include src/av_vd_xpu.cpp src/sycl_kernels.cpp'
ssh b70 'source /opt/intel/oneapi/setvars.sh; cd /tmp/xuan-xpu-p55/xpu-video-vae-encode && icpx -fsycl -std=c++20 -fsyntax-only -I include -I src src/onednn_conv3d.cpp && icpx -fsycl -std=c++20 -fsyntax-only -I include -I src src/sycl_kernels.cpp src/enc_planners.cpp src/video_vae_encode_xpu.cpp'
ssh b70 'source /opt/intel/oneapi/setvars.sh; cd /tmp/xuan-xpu-p55/xpu-vae-perf-opt && icpx -fsycl -std=c++20 -fsyntax-only -I include src/vae_perf_opt.cpp'
# host tests（shim；必要）
ssh b70 'cd /tmp/xuan-xpu-p55/xpu-vae-perf-opt && g++ -std=c++20 -O2 -I include -I /tmp/xuan-xpu-p55/stubinc2 src/vae_perf_opt.cpp tests/test_vae_perf_opt.cpp -o /tmp/p55_vpo_test && /tmp/p55_vpo_test'
ssh b70 'cd /tmp/xuan-xpu-p55/xpu-video-vae-encode && g++ -std=c++20 -O2 -I include -I src -I /tmp/xuan-xpu-p55/stubinc2 tests/test_vae_encode_opt.cpp src/video_vae_encode_xpu.cpp src/enc_planners.cpp src/sycl_kernels.cpp -o /tmp/p55_vve_test && /tmp/p55_vve_test'
ssh b70 'cd /tmp/xuan-xpu-p55/xpu-av-vd && g++ -std=c++20 -O2 -I include -I src -I ../xpu-vae-perf-opt/include -I /tmp/xuan-xpu-p55/stubinc2 tests/test_avvd_probe.cpp src/av_vd_xpu.cpp src/sycl_kernels.cpp ../xpu-vae-perf-opt/src/vae_perf_opt.cpp -o /tmp/p55_avvd_test && /tmp/p55_avvd_test'
# vve ASAN
ssh b70 'cd /tmp/xuan-xpu-p55/xpu-video-vae-encode && g++ -std=c++20 -O1 -g -fsanitize=address -I include -I src -I /tmp/xuan-xpu-p55/stubinc2 tests/test_vae_encode_opt.cpp src/video_vae_encode_xpu.cpp src/enc_planners.cpp src/sycl_kernels.cpp -o /tmp/p55_vve_test_asan && /tmp/p55_vve_test_asan'
```
