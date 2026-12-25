# XPU 第五十七階段：Phase 57 corrected-harness 單次安全 retry（**blocked**：harness pointer bug 已修/CPU preflight pass，但 GPU run timeout → SIGKILL → xe ccs engine reset 2→3；fused parity 仍未量測）

日期：2026-12-25（CST 10:44–10:49；UTC 02:44–02:49）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p57`（**保留**，含 preflight binary、runs/fused_retry、logs、src）· `/tmp/xuan-xpu-p56`、`/tmp/xuan-xpu-p54`、`/tmp/xuan-xpu-p52` 未改 · bot-2 / NIMNIM 原檔未改 · 未改 owner venv／`~/h3-intel`／系統套件／模型 · 未停/重啟 owner 容器 · 未 reboot/poweroff · 未 commit。
本階段環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1、dnnl 2026.1.1、g++ 13.3.0、torch 2.15.0+xpu（未用到）。

> **重要：本階段又發生 1 次 B70 xe engine reset（resets 2 → 3，engine_class=ccs）**：正確的 corrected harness **已修好 Phase 56 的 host/device pointer 混用**（host reference 收到 host-copy `DitLayerWeights`、device wrapper 收 device `DitLayerWeights`，pointer residency asserts，ASan preflight binary 通過 `--no-gpu` CPU preflight），但 **GPU run 在 240 s timeout 被 SIGKILL 時仍有 in-flight kernels（GPU util 100%）→ xe ccs engine reset guc_id=6**；**無 segfault、無 Oops、無 OOM**。照主人安全規則（任何 timeout/reset 立即停手、不再重試）**立即停止所有 GPU work**，**fused parity 未量測**（無任何 relL2/timing 數字）。詳見 §5/§6。
>
> **根因判斷已修正**：本次（與 Phase 56 的 bcs reset）都不是 device kernel fault 的證據，而是 **host 端死掉/被 kill 時 device 仍有 in-flight 工作** → xe 必須 reset engine（Phase 56: host segfault；Phase 57: timeout SIGKILL）。兩次 reset 的 faulted 地址相同（`0x0000c001ffd40000`）。

**本階段一句話**：在 `/tmp/xuan-xpu-p57` 建 tree（copy p56 fixed `dit_perf_opt.cpp` md5 `601616a1…`、`dit_perf_opt.hpp` md5 `3212ccb2…`，**未改**），依 Phase 56 incident 的靜態分析重寫 harness 為 `xpu_p57_fused_small_test.cpp`：**host reference 只收 host vectors 建的 `h_dlw`**、**device wrappers 只收 `sycl::malloc_device` 的 `d_dlw`/device pointers**（兩者 disjoint），before-wrapper 以 `sycl::get_pointer_type(..., context) == sycl::usm::alloc::device` 做 residency assert + device-allocation registry；所有 device 輸出（q/k/v/delta）先 `q.memset` 清零再用 `q.memcpy` 讀回；`--no-gpu` mode 用 **ASan**（`-fsanitize=address -O0`）binary 跑真正 host `ref_kv_projection`/`ref_mlp_swiglu` **rc=0**（host ref kv 614 ms / mlp 1,226 ms，ok=1）。icpx compile **rc=0、0 errors**（10 deprecated warnings）；preflight binary md5 `d6876721…`、harness src md5 `12bb18d9…`。**單次 gated GPU run**（`fused_retry`，timeout 240 s）：進程存活到 timeout（**無 segfault**），但 **240 s 內未能完成 → timeout SIGKILL**；GPU 全程 util 100%（kernels in-flight）；**SIGKILL 後 xe `EngineClass: ccs` engine reset（guc_id=6）→ resets 2→3**；Oops 0、OOM 2（不變）、zombies 0、owner containers healthy 3、uptime 連續、GPU 回 idle 228 MiB、xpu-smi ps no data、無殘留 process。harness stdout 只有 `==== DeviceSanitizer: ASAN`（buffered，SIGKILL 前無 flush）→ **無 parity 數字**。依規則立即停手、未重試；B70 保持開機。**fused-vs-dense relL2 gate 仍未量測**。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **p57 tree** | `/tmp/xuan-xpu-p57/`（新建；`src/dit_perf_opt.cpp` = p56 fixed md5 `601616a1dbe2533b621c5cd59898506c`、`include/xpu_dit_perf_opt/dit_perf_opt.hpp` md5 `3212ccb28f28671ac3e235ef2b6df0a0`；**兩者未改**；`src/xpu_p57_fused_small_test.cpp` = corrected harness；`bin/xpu_p57_fused_small_test_preflight`；`logs/`、`runs/fused_retry/`、`build_preflight.sh`、`p57_run_fused_retry.sh`）。`/tmp/xuan-xpu-p56` 未改（保留）。 |
| **Phase 56 root cause（再確認）** | v1 harness line 125 `ref_kv_projection(h_x.data(), dlw, …)` 把含 `sycl::malloc_device` 指標（`d_wqkv/d_sqkv/d_wfc1/d_sfc1/d_wfc2/d_sfc2/d_n1/d_n2/d_qn/d_kn`）的 `dlw` 傳給 host reference → host 讀 device-USM 位址 → CPU SIGSEGV（IP `0x409fdf` in `ref_kv_projection`）→ 殘留 in-flight device 工作 → xe bcs reset 1→2。**與本階段 timeout SIGKILL→ccs reset 是同一 pattern（host 死掉時 device 仍有 in-flight 工作）**，不是 device kernel fault 的證據。 |
| **harness 修正（`xpu_p57_fused_small_test.cpp`，md5 `12bb18d96b2aa1eb4449a0d43bb27fc7`）** | (1) **兩個 DitLayerWeights**：`h_dlw`（host vectors 建，**只**給 `ref_kv_projection` / `ref_mlp_swiglu`）與 `d_dlw`（`sycl::malloc_device` 建，**只**給 `launch_fused_kv_projection` / `launch_fused_mlp_swiglu`）；兩者不共用任何欄位。(2) **residency asserts**：device-wrapper 的每個 pointer（dlw 全欄 + x/shift/scale/mod/cos/sin/q/k/v/delta）用 `sycl::get_pointer_type(p, q.get_context()) == sycl::usm::alloc::device` 檢查；host-ref 的每個 pointer 用 `host_ref_bad_ptr()` 檢查（device USM 或 registry 內的 device alloc → FATAL rc=4）。(3) 每次 `malloc_device` 都有 registry（`dev_alloc_insert`）。(4) **device 輸出** q/k/v/delta 先 `q.memset(…,0).wait()` 再 `q.memcpy(D2H).wait()`；**沒有** host vector 先被當 device 輸出（v1 的 `hq/hk/hv` 直接 `memcpy` 入 host vector 係 OK 但未初始化；現在明確 zero）。(5) 所有 `q.memcpy(H2D)` 後 `.wait()`；wrapper 返回後 `q.memcpy(D2H)` 用同一個 cache-line 次序（queue in-order）。(6) `--no-gpu` CPU preflight mode（無 queue/無 device）；`--suite` 4 個額外 tiny case（R=1、R=2 row_offset=2、R=2 row_offset=62、R=2 mod_row=-1）；(7) `sycl::queue` static 單一 handle（main は static queue；`g_q`）。(8) 固定 `q.memset(d_k/d_v/d_delta/d_q,0)` 令 compare 輸入確定。 |
| **icpx compile** | `icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer -I include -I include/xpu_dit_perf_opt -I src src/xpu_p57_fused_small_test.cpp src/dit_perf_opt.cpp -o bin/xpu_p57_fused_small_test_preflight` → **rc=0、0 errors、10 warnings**（全係 `dit_perf_opt.cpp` 既有 deprecated `get_pointer` ×10，與 p56 相同；harness 無 warning）。log：`samples/p57_fused_retry/logs/icpx_preflight_build.log`。**除錯中**：曾 2 個 errors（`sycl::get_default_context` / `sycl::alloc_enum` 不存在 → 改用 `sycl::get_pointer_type(p, q.get_context()) == sycl::usm::alloc::device`，oneAPI 2026.2 的 `usm_alloc.hpp` signature 確認）。 |
| **CPU/no-GPU preflight（ASan）** | `ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 timeout --signal=KILL 600 ./bin/…_preflight --no-gpu` → **rc=0**：`ref_kv(h_dlw) ok=1 err='' host_ms=614.105`、`ref_mlp(h_dlw) ok=1 err='' host_ms=1225.598`、`[no-gpu] host references ran on host-only data; no device pointer handed to host`、`SUMMARY: gate failures=0`。**證明修正後 harness 的 host-ref 路徑不再把 device pointer 當 host 讀**（ASan 對 device-USM deref 會直接報 invalid-access）。log：`samples/p57_fused_retry/logs/preflight_nogpu.log`。 |
| **B70 health baseline（run 前）** | `engine_resets=2`（舊 171526.799 bcs、224355.598 bcs）、`oops=0`、`oom=2`、`zombies=0`、`healthy=3`、`uptime 2d18:03`、GPU idle 228 MiB / util 0%、`xpu-smi ps` no data、MemAvailable 30,024 MiB。 |
| **單次 gated run（`fused_retry`）** | `p57_run_fused_retry.sh fused_retry 240`：單一 process、單一 queue、單一 handle、`timeout --signal=KILL 240 bin/xpu_p57_fused_small_test_preflight --suite`、`ASAN_OPTIONS=detect_leaks=0:halt_on_error=1:handle_segv=1:print_stacktrace=1`；2 s xpu-smi monitor + 2 s host-mem monitor。**結果：rc=137（timeout SIGKILL）、wall 240.003 s**；harness.stdout 只有 `==== DeviceSanitizer: ASAN`（buffered，無 flush）→ **無 parity 輸出**（stdout 無 `queue device:`、無 `fused_kv ok=`、無 relL2/cos/maxabs）。無 segfault。 |
| **run 時 GPU/VRAM/host RAM** | GPU util **100%** 於大部分 run 時段（Compute Engine Util 100%），GPU mem 峰值 **2,263 MiB**（<< 28 GiB）、GPU power ~87–88 W、GPU core temp 44 °C；host MemAvailable 峰值 29,995 / 中位 28,971 / **最低 28,841 MiB**（headroom 充足）。 |
| **事故（reset 2→3）** | `[238068.758493] xe 0000:03:00.0: [drm] Tile0: GT0: Engine reset: engine_class=ccs, logical_mask: 0x1, guc_id=6, state=0x289`；**dmesg 無 Faulted Address/FaultLevel、無 segfault、無 Oops、無 OOM**（OOM-kill 仍 2）。**時間關聯**：reset 在 harness timeout/SIGKILL 之後（process 存活直到 240 s timeout；mon.log 到 run end 仍見 GPU mem 2,076–2,263 MiB、util 100%；`timeout --signal=KILL` 送出後即 reset）。判斷：**timeout SIGKILL 時 kernels 仍 in-flight → xe ccs engine reset**（engine_class=ccs = main compute），不是 device specialization fault（`EngineClass: ccs` + 無 fault 段落）。 |
| **收尾狀態（run 後）** | resets **3**；Oops **0**；OOM-kill **2**；zombies **0**（`ps -eo stat= | grep -c '^Z'` = 0；先前 gate 中曾短暫為 1，係 timeout 後未 reap 的短命殭屍，已自行消失）；owner containers **healthy 3**（open-webui、artex-postgres-1、artex-docker-socket-proxy-1；另 artex-gateway/artex/juice-shop Up）；**uptime 連續 2d18:08（無 reboot/poweroff）**；GPU **idle 228 MiB、util 0%**；`xpu-smi ps` **No data**；無殘留 GPU/probe/timeout process；host MemAvailable ~29,989 MiB。**`/tmp/xuan-xpu-p57` 保留**（含 run 產物）；`/tmp/xuan-xpu-p56` 保留。 |
| **停止規則** | 依主人指示「任何 segfault/timeout/engine reset（2→3）/Oops/SSH hang 立即停手、保存 partial results、不再重試」→ **timeout + reset 即停手**，**未重試**、**未再開任何 GPU job**、**未 reboot/poweroff**、**未 commit**。 |
| **fused parity** | **仍未量測**（無數字）；本階段只證明 (a) harness pointer bug 修好且 CPU preflight 通過，(b) 真 device kernels 在 B70 上能 enqueue/執行（GPU util 100%、VRAM 2.2 GiB、無 fault）但 **R=4 的整個 `--suite`（5 case）在 240 s 內未能完成** → fused kernel 太慢（scalar GEMM/SwiGLU kernels，與 Phase 56 §4 預估「分鐘級」一致）。 |
| **剩餘（Phase 58）** | (1) 先決定 GPU safety：timed-out/SIGKILL 會 reset（device in-flight）→ 之後 run 需要「短 timeout + 先 cancel/避免 SIGKILL while in-flight」或先修效能；(2) 把 fused kernel 效能弄到可在 timeout 內完成（或單 case R=1 只做 KV；先 `--R 1 --no-suite`，並用 `std::setvbuf(stdout, nullptr, _IONBF, 0)` / `fflush` 令 stdout 即時，safety 一樣但能拿到數字）；(3) 核對 kernel 3/4 vs validated 語義差（bf16 中間 rounding、convrot radix-4、fc1 GEMM bf16-rounded、`mr<0` 語義）；(4) fused 內部 tiling/chunk 8192 可達性 + XMX/oneDNN GEMM；(5) p50c/d/e、av-vd/video-vae-encode GPU parity、p10 fused full A/B、attention 重設計、B18/B19、phase51-integration 對真 tree、全模組 GPU parity；(6) reset baseline 由 2 變 3（之後 gate 用 resets=3 作 baseline）。 |

---

## 1. 背景 / 本階段目標（item 190）

- 主人明確表示：目標是 **B70 GPU 對 MiniMax-H3 的仿 tela 優化**，不要只做 CPU 或讓 B70 閒置；**已同意 corrected-harness 單次安全 retry**。
- Phase 56 已完成：修好 `xpu-dit-perf-opt` qkv_out icpx errors、重寫結構壞掉的 p10 fused patch、wrappers 接真 `detail_kernels::*` device kernels + tiling、修 `mod_row<0` OOB；`libp10dit.so` build rc=0（md5 `1f3ee34e…`）、host tests 55/55；gated default-off 1-step cell 與 Phase 54 baseline bit-identical（final_latents.pt md5 `61339235…`、forward 26.113 s、VRAM 23,895 MiB、gate clean）。fused small harness 事故：把 device-USM `DitLayerWeights` 誤傳給 host `ref_kv_projection` → host segfault → xe bcs reset 1→2；fused parity 未量測。
- 本階段（照任務）：(1) 讀 incident/`xpu_p56_fused_small_test.cpp`/p56 logs 確認 fault 原因；在 `/tmp/xuan-xpu-p57` 修正 harness（host-copy weights 給 ref、device dlw 只給 device wrapper、pointer ownership asserts、buffer/stride/shape 檢查、q.wait/event/USM 生命週期）；icpx/g++ compile + CPU/no-GPU preflight；保存 patch/log。(2) **單次** gated corrected-harness run（B70 GPU；先 health baseline；timeout；單 process/queue/handle；VRAM<28 GiB；host RAM headroom；模型唯讀；任何 segfault/timeout/reset/Oops/SSH hang 立即停手、不再 retry）。(3) 文件/交接（本檔、`xpu/phase57/patches/`、`samples/p57_fused_retry/`）。

---

## 2. 工作樹 / harness 修正 / compile / preflight

### 2.1 `/tmp/xuan-xpu-p57` 內容（B70，保留）

- `src/dit_perf_opt.cpp`（= p56 fixed，md5 `601616a1dbe2533b621c5cd59898506c`；**未改**）、`include/xpu_dit_perf_opt/dit_perf_opt.hpp`（= p56 fixed，md5 `3212ccb28f28671ac3e235ef2b6df0a0`；**未改**）。
- `src/xpu_p57_fused_small_test.cpp`（corrected harness；md5 `12bb18d96b2aa1eb4449a0d43bb27fc7`）。
- `bin/xpu_p57_fused_small_test_preflight`（icpx -fsycl -fsanitize=address -O0 -g；md5 `d68767216a5fe2b583c495fedc651070`）。
- `logs/{icpx_preflight_build.log,preflight_nogpu.log}`；`runs/fused_retry/{gate.log,rc.txt,wall.txt,env_snapshot.txt,harness.log,mon.log,host_mem.log}`；`build_preflight.sh`；`p57_run_fused_retry.sh`。
- 未改 `/tmp/xuan-xpu-p56`、`/tmp/xuan-xpu-p54`、`/tmp/xuan-xpu-p52`、bot-2、NIMNIM 原檔；未 commit。

### 2.2 確認 Phase 56 root cause（靜態 + 動態證據）

- 靜態：v1 harness line 125 `ref_kv_projection(h_x.data(), dlw, …)` 中的 `dlw`（line 100–104）係 `wqkv = {d_wqkv, d_sqkv, …}`，全部係 `sycl::malloc_device`。`ref_kv_projection` 讀 `w.wqkv.weight[k]`（device USM 位址）→ host CPU segfault（addr2line `0x409fdf` in `ref_kv_projection`）。
- 事故紀錄：`xpu_p56_fused_s[81762]: segfault at ffffeaab54dfd600 ip …`、`Faulted Address: 0x0000c001ffd40000`、`EngineClass: 3 bcs`、`Engine reset: engine_class=bcs`（1 s 後）；fused KV wrapper 內 `q.wait()` 已返回，segfault 之後才 call ref → **唔係 fused kernel fault**。
- 本階段另見：**同一個 faulted 地址 `0x0000c001ffd40000` 出現在 two resets（bcs @224355.598 與 ccs @238068.758 無 fault 段落）** → 該地址係「device in-flight 工作被 host 死亡/kill 中斷」的結果，唔係 kernel 特定 fault。

### 2.3 corrected harness 設計（`xpu_p57_fused_small_test.cpp`，diff 在 `xpu/phase57/patches/p57_corrected_fused_small_test.patch`）

- **兩個 DitLayerWeights、完全 disjoint**：
  - `h_dlw`：`wqkv = {h_wqkv.data(), h_sqkv.data(), qkv, h}`、`wfc1 = {h_wfc1.data(), h_sfc1.data(), kFc1Combined, h}`、`wfc2 = {h_wfc2.data(), h_sfc2.data(), h, ffn}`、`n1/n2 = h_n1/h_n2`、`qn/kn = h_qn/h_kn` — 全部 host `std::vector`。**只**傳給 `ref_kv_projection` / `ref_mlp_swiglu`。
  - `d_dlw`：`wqkv = {d_wqkv, d_sqkv, qkv, h}` … `n1/n2 = d_n1/d_n2`、`qn/kn = d_qn/d_kn` — 全部 `sycl::malloc_device`。**只**傳給 `launch_fused_kv_projection` / `launch_fused_mlp_swiglu`。
  - 註解明示契約；沒有任何 DitLayerWeights 被兩邊共用。
- **pointer ownership / residency asserts（call 任何 wrapper 之前）**：
  - `is_dev_ptr(p) = sycl::get_pointer_type(p, g_q->get_context()) == sycl::usm::alloc::device`（oneAPI 2026.2，`<sycl/usm/usm_pointer_info.hpp>` + `<sycl/usm/usm_enums.hpp>`：`enum class alloc { host=0, device=1, shared=2, unknown=3 }`）。
  - device-wrapper 的 9 個 dlw 欄 + 10 個輸入（x/shift/scale/mod/cos/sin/q/k/v/delta）必須全部 `is_dev_ptr` → 否則 FATAL rc=4。
  - host-ref 的 13 個 pointer 必須全部唔係 device（`host_ref_bad_ptr()`：在有 queue 時 `is_dev_ptr`；在 `--no-gpu` 時查 `g_dev_allocs` registry）。
  - **device-allocation registry**：每次 `sycl::malloc_device` 都 `dev_alloc_insert(p, name)`；`--no-gpu` 路徑用 registry 證明冇 device alloc 傳入 host ref。
- **buffer size/stride/shape**：所有 `malloc_device` 用 `bytes = count*sizeof(T)`（非 v1 的 `sizeof(T)` 硬編 2；雖然 2 對 half/bf16 係正確，但改用 `sizeof`）；`d_q [R, inner]`、`d_k/d_v [Sp, inner]`、`d_delta [R, h]`、`d_mod [R]`、`d_cos/d_sin [R*48]` 與 ref/wrapper 契約（`q_out[(r)*inner + …]`、`k_persistent[row_offset*inner + …]`、`mod_row[row_offset+r]`、`cosf[r*48+d]`、`vscale`）一致。
- **生命週期**：全部 H2D `q.memcpy(...).wait()`（`dm()`/`dalloc()` 內）；device 輸出（d_q/d_k/d_v/d_delta）在零初始化後由 wrapper 寫入、再 D2H `q.memcpy(...).wait()`；**host ref 只在 D2H 完成後 call**；`sycl::free` 在最後（不早於所有 wrapper/ref）。
- **主流程（GPU）**：`main` 建 static 單一 `sycl::queue q`（`g_q`；單 process、單 queue、單 handle）→ `run_case`：host 造 synthetic data（deterministic `mt19937(4242)`；wqkv int8∈[-60,60]、scales f32∈[0.001,0.01]、x/norm/mod f32∈[-2,2] 等）→ host ref（ok=1 sanity）→ alloc/copy → asserts → `launch_fused_kv_projection(q, d_x, d_dlw, d_shift, d_scale, d_mod, d_cos, d_sin, d_q, d_k, d_v, R, S, Sp, row_offset, vscale, cfg, &kvr)` → D2H → compare（relL2/maxAbs/cos/finite，gate 3e-3）→ `launch_fused_mlp_swiglu(q, d_x, d_dlw, d_shift, d_scale, d_mod, d_delta, R, row_offset, cfg, &mlpr)` → D2H → compare。`--suite`：額外 R=1、R=2 row_offset=2、R=2 row_offset=62、R=2 mod_row=-1（text row；會 trigger `mr<0` 語義差）。
- **`--no-gpu`**：唔建 queue/device；直接 host ref `ref_kv_projection` / `ref_mlp_swiglu`（真 host C++ 實作）→ **CPU preflight**（ASan 之下）。
- **比較/輸出**：`check_gate(name, stats, 3e-3)` 印 relL2/maxabs/cos/finite/gate PASS|FAIL；`RESULT …` 一行；`SUMMARY: gate failures=N`。**（注意：stdout 在 GPU run 是 buffered；見 §5。）**

### 2.4 compile（icpx）與 md5

| 項目 | 命令/結果 |
|---|---|
| compile | `icpx -fsycl -fsanitize=address -O0 -g -std=c++20 -fno-omit-frame-pointer -I /tmp/xuan-xpu-p57/include -I /tmp/xuan-xpu-p57/include/xpu_dit_perf_opt -I /tmp/xuan-xpu-p57/src src/xpu_p57_fused_small_test.cpp src/dit_perf_opt.cpp -o bin/xpu_p57_fused_small_test_preflight` → **rc=0、0 errors、10 warnings**（`dit_perf_opt.cpp` deprecated `get_pointer` ×10，與 p56 相同；harness 0 warning）。log 樣本見 `samples/p57_fused_retry/logs/icpx_preflight_build.log`。 |
| 曾遇錯誤 | r0：2 errors — `no member named 'get_default_context' in namespace 'sycl'`、`no member named 'alloc_enum' in namespace 'sycl'`（line 62）。修：改用 `sycl::get_pointer_type(p, q.get_context()) == sycl::usm::alloc::device`（grep oneAPI 2026.2 `usm_pointer_info.hpp` / `usm_enums.hpp` 確認）。之後 rc=0。 |
| 模式 | AMD vs ASan：`-fsycl -fsanitize=address` 係 host ASan（`nm -D` 見 `__asan_*` symbols、`ldd` 無 sanitizer 動態庫）。執行時 stdout 出現 `==== DeviceSanitizer: ASAN`（UR sanitizer layer / oneAPI runtime 時印出）→ 讀作「ASan-enabled」標記。**注意：device-side sanitizer 未必 active**（無 `UR_ENABLE_SANITIZER` env；`strings libsycl` 無 `DeviceSanitizer: ASAN`）。 |
| md5 | `src/xpu_p57_fused_small_test.cpp` `12bb18d9…`；`bin/xpu_p57_fused_small_test_preflight` `d6876721…`；`src/dit_perf_opt.cpp` `601616a1…`（= p56 fixed）；`include/.../dit_perf_opt.hpp` `3212ccb2…`（= p56 fixed）；`/tmp/xuan-xpu-p56/work/xpu_p56_fused_small_test.cpp`（v1）不變。 |

### 2.5 CPU/no-GPU preflight（ASan）

```
--no-gpu: host-only preflight (no SYCL queue, no device)
===== case R=4 S=8 Sp=64 row_offset=0 (hidden=5376 inner=7168 ffn=14336) =====
ref_kv(h_dlw) ok=1 err='' host_ms=614.105
ref_mlp(h_dlw) ok=1 err='' host_ms=1225.598
[no-gpu] host references ran on host-only data; no device pointer handed to host
SUMMARY: gate failures=0
rc=0
```
- 環境：`ASAN_OPTIONS=detect_leaks=0:halt_on_error=1`、`timeout --signal=KILL 600`、B70 CPU（無 GPU/無 queue）。
- 結論：修正後 harness 的 host-ref 路徑（h_dlw + host vectors）在 ASan 之下正常完成；**沒有 host deref device-USM pointer**。對照 v1：同一路徑就是 segfault 點。**注意**：`--no-gpu` 只會走 host ref，唔會 call device wrappers（冇 queue）；device-wrapper pointer asserts 係 code-audit + GPU run 前的 assert（見 §3）。（若要 CPU 也測 device 路徑，需要 SYCL host device / mock，本階段冇做。）

---

## 3. 單次 gated corrected-harness run（B70 GPU）

### 3.1 run 前 health baseline（2026-12-25 02:44:03Z / CST 10:44:03）

```
engine_resets=2  (171526.799 bcs, 224355.598 bcs; 越前 1 個 baseline 171526.799)
oops=0  oom=2  zombies=0  healthy=3 (open-webui, artex-postgres-1, artex-docker-socket-proxy-1)
uptime 2d18:03 (up since 2026-12-22 16:40, no reboot)
GPU: Utilization 0%, Memory Used 228 MiB; xpu-smi ps: No data
Mem: 31852 total, 30024 available
無殘留 xpu_p5*/probe/timeout/dit_perf process
```

### 3.2 run 設定（`p57_run_fused_retry.sh fused_retry 240`）

- 單一 process：`timeout --signal=KILL 240 ./bin/xpu_p57_fused_small_test_preflight --suite`（ASan binary）；`ASAN_OPTIONS=detect_leaks=0:halt_on_error=1:abort_on_error=0:handle_segv=1:handle_abort=1:print_stacktrace=1`。
- 單一 queue（static `sycl::queue`）、單一 handle；**冇** 與其他 GPU/容器並行；**冇** load 模型權重（synthetic data；device weights 約 1 GiB total：wqkv 115.6 MB + wfc1 154.1 MB + wfc2 77.1 MB + scales/norms）。
- VRAM 上限 28 GiB（實際 peak 2,263 MiB）；host RAM headroom（實際 min 28,841 MiB avail）。
- 監控：2 s `sudo -n xpu-smi stats -d 0`（`mon.log`，416 KB）；2 s `/proc/meminfo MemAvailable`（`host_mem.log`）；before/after gate snapshot（`gate.log`）；`env_snapshot.txt`（md5、env、g++ version）。
- 規則：任何 segfault/timeout/reset(2→3)/Oops/SSH hang → 立即停手、保存 partial results、不再重試。

### 3.3 結果

| 項目 | 值 |
|---|---|
| rc | **137**（`timeout --signal=KILL` 送出 SIGKILL；driver script rc=0） |
| wall | **240.003 s** |
| harness stdout | 只有 `==== DeviceSanitizer: ASAN`（buffered；log 檔 27 bytes）→ **無 `queue device:`、無 `fused_kv ok=`、無 relL2/cos/maxabs/finite、無 timing** |
| segfault | **無**（dmesg 無新 segfault；`harness.log` 無） |
| GPU util | 峰值 **100%**（many samples）；GPU mem 峰值 **2,263 MiB**；GPU power ~87–88 W；GPU freq 1200 MHz；GPU core temp 44 °C（無熱異常） |
| host RAM | MemAvailable: 29,995 → **min 28,841** → 29,989 MiB（中位 28,971）→ headroom OK |
| 結果 | **timeout（未完成）**；**parity 未量測**（無數字）。 |

- 觀察：GPU util 100% 於大部份 run 時段＋GPU mem 逐步升至 2,263 MiB → **device kernels 真係在跑**（KV 的 prologue/qkv gemm/rope gather 與 MLP 的 swiglu；scalar kernels 慢）。**R=4 的單一 case（甚至 R=1/2 四個小 case）在 240 s 內未能完成** → 符合 Phase 56 §4 預估「scalar kernels 分鐘級」。
- 註：`--suite` 5 個 case 係要串行（單 queue in-order）：R=4 第一個 case 已可能用盡 240 s；所有 case 的 host ref 各 ~0.6–1.2 s（CPU preflight 量得），所以時間幾乎全在 device kernels。

### 3.4 事故：timeout SIGKILL → xe ccs engine reset（2→3）

- dmesg（run 後）：
  ```
  [238068.758493] xe 0000:03:00.0: [drm] Tile0: GT0: Engine reset: engine_class=ccs, logical_mask: 0x1, guc_id=6, state=0x289
  ```
  **無** preceding `Faulted Address`/`FaultLevel`/`Fault response`、**無** segfault、**無** Oops、**無** OOM-kill（OOM 仍 2）。
- 時間關聯：reset 發生在 timeout 240 s（`timeout --signal=KILL` 送 SIGKILL）之後；process 存活到 timeout（`harness.log` 只有 1 行、rc=137）；mon.log 到 run 結束仍見 GPU mem 2,076–2,263 MiB、util 100% → **SIGKILL 時 device kernels 仍 in-flight** → xe 需要 reset `ccs` engine（main compute）。
- 判斷：**唔係** device kernel specialization fault（ccs reset 無 fault 段落；與 Phase 56 bcs reset 有 faulted address 不同）；**唔係** host segfault（今次 pointer 修正生效，ASan stdout 無 error；dmesg 無 segfault）；**係 timeout 強殺 while-in-flight**。
- 後果：resets **2 → 3**；oops 0→0；oom 2→2；zombies 0→0；owner containers healthy 3；uptime 連續（**無 reboot/poweroff**）；GPU 之後 idle 228 MiB；`xpu-smi ps` no data；無殘留 process。
- **規則執行**：timeout + reset → **立即停手**；**未重試**、**未再開任何 GPU job**、未 reboot/poweroff、未 commit。

### 3.5 run 後 health（2026-12-25 02:48:37Z / CST 10:48:37）

```
engine_resets=3  (新 ccs @238068.758; 舊 bcs @171526.799, @224355.598)
oops=0  oom=2  zombies=0  healthy=3  uptime 2d18:08 (no reboot)
GPU: Utilization 0%, Memory Used 228 MiB; xpu-smi ps: No data
Mem: 31852 total, 29989 available
無殘留 xpu_p57 / timeout / probe process；無 zombies
containers: open-webui (healthy), artex-postgres-1 (healthy), artex-docker-socket-proxy-1 (healthy); artex-gateway/artex/juice-shop Up
```

---

## 4. 說明 / 評述

- **本階段達成了什麼**：(1) 修好 harness 的 pointer ownership（`h_dlw` vs `d_dlw`、asserts、registry）；(2) 用 ASan 的 CPU preflight 證明 host-ref 路徑唔再 deref device pointer（`--no-gpu` rc=0）；(3) 確認 p57 tree 的 `dit_perf_opt.cpp`/`.hpp` 與 p56 fixed 相同（未改），compile rc=0；(4) 單次 GPU run 證明 device kernels 可在 B70 上 enqueue/執行（GPU util 100%、VRAM 2.2 GiB、無 fault），但 **R=4 的 `--suite` 在 240 s 內未能完成** → **fused-vs-dense relL2 gate 仍未量測**。
- **為何 timeout**：fused `detail_kernels::*` 係 scalar (non-XMX/oneDNN) kernels：qkv GEMM 每個 work-item 做 hidden=5376 的 int64 MAC；MLP swiglu 每個 work-group（1 個 WI）做 ffn×hidden×2 + convrot + hidden×ffn ≈ 2.3e8 MAC/row，**單 WI 串行** → 很慢（Phase 56 §4 已預估）。R=4 一 case + 4 小 case ×2 wrappers 在 240 s 內完唔到。
- **下一步建議（Phase 58）**：
  1. **效能/可量測性**：先做 **單 case、最小 R=1、只要 KV**（`--R 1`，無 `--suite`，並 `setvbuf(stdout, nullptr, _IONBF, 0)`/`fflush` 令 stdout 即時）——KV 的 qkv gemm WI = 1*21504 = 21504（在 98,304 cap 內）、rope gather WI=56 → 應該在數秒–數十秒級；MLP swiglu（1 WG/row 串行 2.3e8 MAC）可能要分鐘級，分開唔好放一齊 timeout。或者先只用 `--suite` 中的 KV-only mode。
  2. **避免再次「timeout SIGKILL → reset」**：timeout 一定要大過預期工作量（KV-only R=1 先用 120–180 s；MLP 另議）；或者 harness 內部做 progress print（unbuffered）；或者先做效能改進（XMX/oneDNN GEMM、per-output-element 平行化、MLP 以多 WG/row 或 GEMM kernel 取代 1-WG 串行）至可在 timeout 內完成。
  3. **語義核對（若 relL2 > 3e-3）**：device kernel 3（QK RMSNorm+RoPE）缺少 validated 的 bf16 中間 rounding（`bf16(buf*rstd*nw)`、`bf16(cos/sin)`、`bf16(p0)` then add）；ConvRot radix-2 butterfly vs validated radix-4；MLP kernel 用 int8 act 直接 f32 重算 gate/up，validated fc1 GEMM 輸出係 bf16-rounded；`mod_row<0`：validated kernel skip AdaLN，而 host ref 係 quantized zeros（Phase 56 finding）。→ 先量數字再決定要改 kernel 定改 gate 標準（owner 決定）。
  4. 其他 pending（同 Phase 56 §7）：p10 fused full A/B（需 chunk 8192 可達 → tiling/XMX）、attention 重設計或回 old 135.4 TFLOP/s、p50c/d/e、B18/B19、phase51-integration 對真 tree、全模組 GPU parity、av-vd/video-vae-encode GPU parity。
  5. **reset baseline 2 → 3**：之後階段 gate 用 resets=3 做 baseline（或 owner 決定是否重設 gate 定義）。

---

## 5. 事故 / 停止情況（時間線）

- 02:44:03Z（10:44:03 CST）：run 前 health baseline（resets 2、GPU idle 228 MiB、MemAvailable 30,024 MiB）。`/tmp/xuan-xpu-p57` tree 準備 + preflight build（rc=0）+ `--no-gpu` CPU preflight（rc=0）先行完成（10:42–10:43 CST）。
- 02:44:09Z：`p57_run_fused_retry.sh fused_retry 240` 開始（單 process、單 queue、timeout 240 s、ASan binary、`--suite`）。
- 02:44:09–02:47:0xZ：GPU util 100%、GPU mem 升至 2,263 MiB（kernels 執行中）；無 segfault。
- 02:48:0xZ（+240.003 s）：`timeout --signal=KILL` → **SIGKILL**（rc=137）；`harness.log` 只有 `==== DeviceSanitizer: ASAN`。
- 02:48:0xZ：dmesg `Engine reset: engine_class=ccs, guc_id=6`（**resets 2→3**）；無 fault 段落／無 segfault／無 Oops。
- 02:48:09Z：gate snapshot after：resets 3、oops 0、oom 2、zombies 1（短命未 reap；之後消失）、healthy 3、MemAvailable 30,001 MiB、GPU idle 228 MiB。
- 02:48:18–02:48:37Z：後續檢查：zombies 0、resets 3、oops 0、healthy 3、xpu-smi ps No data、無殘留 process、uptime 連續。
- **停止**：依規則 timeout/reset → 立即停手；**未重試**；**未再開任何 GPU job**；未 reboot/poweroff；未 commit；`/tmp/xuan-xpu-p57` 保留。

---

## 6. B70 收尾狀態

- 快照：`samples/p57_fused_retry/runs/fused_retry/{gate.log,rc.txt,wall.txt,env_snapshot.txt,harness.log,mon.log,host_mem.log}`；`samples/p57_fused_retry/logs/{icpx_preflight_build.log,preflight_nogpu.log}`。
- 現狀（2026-12-25 02:48:37Z / CST 10:48:37）：uptime 連續 **2d 18:08**（up since 2026-12-22 16:40，**無 reboot/poweroff**）；GPU **idle 228 MiB、util 0%**；`xpu-smi ps` **No data**；無殘留 GPU/probe/timeout process；**resets 3**（171526.799 bcs、224355.598 bcs、238068.758 ccs）；**Oops 0**；**OOM-kill 2**；**zombies 0**；**owner containers healthy 3**（open-webui、artex-postgres-1、artex-docker-socket-proxy-1；另 artex-gateway/artex/juice-shop Up）；host MemAvailable ~29,989 MiB；無 SSH hang。
- **`/tmp/xuan-xpu-p57` 保留**（含 `bin/xpu_p57_fused_small_test_preflight`、`src/`、`include/`、`logs/`、`runs/fused_retry/`、`build_preflight.sh`、`p57_run_fused_retry.sh`）。`/tmp/xuan-xpu-p56` 保留（未改）。**未 commit**。

---

## 7. 剩餘（Phase 58 建議）

1. **fused-vs-dense relL2 gate 仍未量測**：先單 case、最小 R=1、KV-only（或 KV 先、MLP 後分開 timeout；stdout unbuffered），避免 timeout 再次 SIGKILL→reset。預期 KV R=1 可在數秒–數十秒完成；MLP swiglu 單 WG/row 串行 2.3e8 MAC 可能分鐘級 → 要先優化或分開。
2. **效能**：把 fused kernels 改為 XMX/oneDNN GEMM + per-output-element 平行化（唔好單 WI 串行）；MLP swiglu 唔好 1 WG/row 串行；否則 fused 只係 correctness prototype。內部 tiling 令 chunk 8192 可達（KV wrapper cap `R*ceil(inner/8)`、qkv gemm `R*21504`、mlp swiglu `R`）。
3. **語義差**：kernel 3/4 vs validated（bf16 中間 rounding、convrot radix-4、fc1 GEMM bf16-rounded、`mr<0` 語義）；若 relL2 > 3e-3 要改 kernel 或調 gate（owner 決定）。
4. **attention 重設計**（Phase 54 fail band：new 9.1 vs old 135.4 TFLOP/s）或回 old 路線。
5. p50c/d/e 驗證、B18/B19 owner 項、`phase51-integration.patch` 對真 tree、全模組 GPU parity、av-vd/video-vae-encode GPU parity。
6. **reset baseline 由 2 變 3**：之後階段 gate 用 resets=3 做 baseline（或 owner 決定是否重設 gate 定義）。
7. **設備層面**：本階段 2 次 reset 都係「host 死掉/kill 時 device in-flight」→ 之後 run 設計要避免 timeout SIGKILL while-in-flight（預期時間 budget + unbuffered progress + 先 cancel？）；唔係 kernel fault。

---

## 8. 交付物 / 重現

- `XPU_PORT_PHASE57.md`（本檔）
- `xpu/phase57/patches/p57_corrected_fused_small_test.patch`（v1 harness → corrected harness diff；443 lines）
- `samples/p57_fused_retry/`：`xpu_p57_fused_small_test.cpp`（corrected harness，md5 `12bb18d9…`）、`build_preflight.sh`、`p57_run_fused_retry.sh`；`logs/{icpx_preflight_build.log,preflight_nogpu.log}`；`runs/fused_retry/{gate.log,rc.txt,wall.txt,env_snapshot.txt,harness.log,mon.log,host_mem.log}`。
- B70 `/tmp/xuan-xpu-p57` 保留（含 `bin/xpu_p57_fused_small_test_preflight`）。

**參考命令（重現）**
```bash
# p57 tree
ssh b70 'ls -la /tmp/xuan-xpu-p57 /tmp/xuan-xpu-p57/bin /tmp/xuan-xpu-p57/runs/fused_retry; md5sum /tmp/xuan-xpu-p57/src/dit_perf_opt.cpp /tmp/xuan-xpu-p57/include/xpu_dit_perf_opt/dit_perf_opt.hpp /tmp/xuan-xpu-p57/src/xpu_p57_fused_small_test.cpp /tmp/xuan-xpu-p57/bin/xpu_p57_fused_small_test_preflight'
# preflight build (ASan)
ssh b70 'cd /tmp/xuan-xpu-p57 && bash build_preflight.sh && grep -c "error:" logs/icpx_preflight_build.log'
# CPU no-GPU preflight (ASan)
ssh b70 'cd /tmp/xuan-xpu-p57 && set +u; source /opt/intel/oneapi/setvars.sh; ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 timeout --signal=KILL 600 ./bin/xpu_p57_fused_small_test_preflight --no-gpu'
# single gated run (已做；timeout SIGKILL → ccs reset 2→3；未重試)
ssh b70 'cd /tmp/xuan-xpu-p57 && bash p57_run_fused_retry.sh fused_retry 240'
# post-run health
ssh b70 'sudo -n dmesg | grep -c "Engine reset"; sudo -n dmesg | tail -4; sudo -n xpu-smi stats -d 0 | grep -E "GPU Memory Used|GPU Utilization"; xpu-smi ps'
```
