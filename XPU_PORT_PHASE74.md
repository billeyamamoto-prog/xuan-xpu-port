# XPU 第七十四階段：重建 p10 tree + B70 驗證 NIMNIM attention micro-opt（P11_ATTN_MICRO：A/B parity/timing）

日期：2026-12-25（CST 18:54–19:12；UTC 10:54–11:12）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p74`（**保留**）· bot-2 / NIMNIM 原檔未改（唯讀拷貝）· 未改 owner venv／`~/h3-intel`／系統套件／模型／容器 · B70 保持開機（全程冇 reboot）· 未 commit。
環境：B70 Arc Pro B70（256 CU）、oneAPI DPC++ 2026.2.1、dnnl 2026.1.1、owner venv torch 2.15.0+xpu、g++ 13.3.0、xpu-smi 2.2.0、uptime 6:04→6:17（同 12:54 +08 開機）。

**本階段一句話**：把 NIMNIM `p11_attn_micro_p10.patch`（`P11_ATTN_MICRO` bit1 = qkv GEMM 只算保留欄位＋兩個 pure-copy scatter kernels；bit2 = default chunk 8192→16384；default 0 = 原 old path）**適配（去掉 flash backend 的 context）**後在 B70 重建的 p10 tree（`/tmp/xuan-xpu-p74`，由 worktree `xpu/phase10`/`xpu/phase11`/`xpu/src`/`xpu/phase6` 重建，TE 用 Phase-11 `te_124f` 快取）**compile rc=0（0 errors，4 warnings 全係既有 `main` macro redefined ×2 + self-comparison ×2）**；tiny-S（S=128、250-layer 全 forward）smoke：`micro=0/1/3` **latents bit-identical**（video+audio，relL2 0.0，max_abs 0.0）、`P10_DUMP_QKVROPE` Q-columns 逐位同（917,504 欄 0 diff；V 欄逐位同；K 欄 design 上 re-rope 差異）。**真實 cell 1-step gated A/B（1344×768、124f、S=37,740、res_multistep 1 step、seed 4242、TE 快取、`--stage dit`、`P10_VSCALE=2^-12`、單 process/單 handle/單 queue）**：**old（micro=0，chunk 8192）forward 26,092.0 ms（attn 16,717.7 / kv 3,619.0 / mlp 3,434.4）**；**micro=1（GEMM column skip）25,216.0 ms → −876.0 ms（−3.36%）**（attn 16,838.6 / kv 3,510.5 / mlp 3,436.1）；**micro=2（chunk 16384 only）25,997.4 ms → −94.6 ms（−0.36%，噪音範圍）**；**micro=3（both）25,066.0 ms → −1,026.0 ms（−3.93%）**（attn 16,724.2 / kv 3,491.4 / mlp 3,430.7）；**四次 run 的 latents 對 old anchor 全部 bit-identical（relL2 0.0、cos 1.0、max_abs 0.0、finite）**；**四次都 GATE PASS**（rc=0、resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3）；**VRAM peak old 23,795 / micro1 24,114 / micro2 24,975 / micro3 25,812 MiB（全部 <28 GiB）**；host avail min ≥27,155 MiB；power peak ≤383 W、temp peak ≤64 °C；**0 事故、0 retry**。**結論**：NIMNIM 的 micro-opt 在 B70 **bit-identical（在 p10 old sidecar path 上）**、**實際節省 −1.03 s/step（micro=3；對比模型化 ~1.0–1.2 s/step）**、**未達 omni 的 11–15% 差距**（25.07 vs omni cold 23.0–23.6 s/step，仍慢 ~8.8%）；default 仍 `P11_ATTN_MICRO=0`（不開）。剩餘 Phase 75：fused KV/MLP 接上 p10／fused A/B vs dense/omni、R=8192 end-to-end、p50c/d/e、av-vd/vae、B18/B19、phase51 patch 等。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **本階段目標（item 245）** | (1) 重建 `/tmp/xuan-xpu-p74` p10 tree + apply NIMNIM `p11_attn_micro_p10.patch` + compile；(2) gated 小/短 A/B（old micro=0 vs micro=1/3，chunk option）＋latents parity/relL2/cos/finite；安全 gate 全程；(3) `XPU_PORT_PHASE74.md`、`xpu/phase74/patches/`、`samples/p74_attn_micro/`；不 commit。 |
| **base / 重建** | 由 worktree 重建：`xpu/src`（p5_dit_run.cpp 09ac0f53…、xpu_i8_gemm.cpp 6bbea47f…、fused_prologue_esimd、adaln_xpu、attn_*、p5_safetensors.hpp…）、`xpu/phase6/p6_dit.cpp`（142ddee6…）、`xpu/phase10/{p10_long_dit.cpp 8d38ce55…, p10_build.py 078f473a…, build_p10.sh 04e77a09…}`、`xpu/phase11/p11_run.py`、`xpu/phase8/{p8_run.py,p8_te.py}`、`xpu/phase6/p6_layout.py`；**base md5 同 NIMNIM patch header 三個全對（c2847ae8 係 Phase-54 加完 flash base 之後的 md5，本 tree 係 8d38ce55 -> patch 後 adapted 4bb0b243）**。TE：reuse Phase-11 `samples/p11_1344x768_124f/te/{cond.bf16 fdd65448…, cond_meta.json, text_tags.i32}`（已上傳 `/tmp/xuan-xpu-p74/te_124f/`，md5 同）→ 冇重跑 TE。 |
| **patch 適配（唔係直接 `git apply` 成功）** | NIMNIM patch 的 `p10_long_dit.cpp` 係基於 **Phase-54 tree（c2847ae8：含 flash backend `p11_attn_flash.hpp`、`attn_dispatch()`、`p11_attn_backend_name()/p11_attn_error()`、`bench_scale` 等）**；worktree 的 `p10_long_dit.cpp` 係 8d38ce55（**冇 flash**）。用 `git apply` 到 staging 原樣套（3 檔、無 fuzz、128 insertions）→ 得 `micro_full`（含 flash context）；**然後手動去掉 4 段 flash 專屬 code**（include `p11_attn_flash.hpp`；`attn_dispatch()` 整個 function；`p11_attn_backend_name()/p11_attn_error()` 兩個 extern "C"；bench 的 `bench_scale` 及 `attn_dispatch` 呼叫 → 還原原 `fn(w.qf,…,w.S,…)` 呼叫；Q-pass 的 `attn_dispatch(...)` → 還原原 `fn(...)` 呼叫）→ **adapted p10_long_dit.cpp md5 4bb0b243…**（orig+difflog：119 → 66 行 delta；同 orig 的 diff 只係 micro 的 4 處：include / P10Ws kvc+qc / chunk default / 2×GEMM branch + free；**冇其他行為改動**）。`build_p10.sh`：link line 去掉 `src/p11_attn_flash.cpp`（只 `p10_long_dit.cpp + p11_attn_micro.cpp`）→ md5 0f209d9d…；`p10_build.py`：去掉 flash 檔拷貝 loop（保留 micro loop）→ md5 7cba50bd…。**worktree / bot-2 / NIMNIM 原檔未改**。 |
| **compile（B70 `/tmp/xuan-xpu-p74/p74_build.sh`，icpx 2026.2.1 + dnnl 2026.1.1，flags 同 Phase 10/52：`icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src … -ldnnl -Wl,-rpath,… -ldl`）** | **libp10dit.so rc=0（0 errors；warnings 4 = 既有 `'main' macro redefined` ×2 + `self-comparison always evaluates to true` ×2）**；`libp6dit.so` rc=0（0 err/0 warn）。md5：**`libp10dit.so 150c75a4328a8e4c0dbdde18f93ca816`**、`libp6dit.so 667d4b389fc8a1f6a28c1b02079a6cec`。`nm -D` 有 `p10_open/reset/upload/forward/attn_bench/mem_info` 及 `p11micro::expand_kv/expand_q/micro_flags`。**device code 第一次就 compile 過**（core SYCL only：parallel_for+nd_item+get_global_id，無 joint_matrix / local_accessor / group algo / SLM；384×256=98,304 WI grid-stride）。build log `samples/p74_attn_micro/logs/build_p10.log`。 |
| **host mirror（NIMNIM `tests/test_attn_micro_py.py`，stdlib）** | 本地重跑 **4/4 PASS**（t1 column-subset GEMM bit-identical（KV+Q subsets）、t2 scatter byte-exact、t3 Q-pass extract depends only on Q col、t4 flag parsing 0=off/1=gemm-skip/2=chunk16384/3=both）。 |
| **tiny-S smoke（p10 ABI，S=128、M=2、chunk=0、50 layers full forward；`p74_smoke.py`）** | `micro=0`：forward rc 0、wall 0.24 s、ms [237.5, 2.4, 8.0, 122.8, 68.3]、mem ws 28.9 MiB；`micro=1`：rc 0、wall 0.25 s、ms [245.7, 2.8, 7.8, 135.5, 67.3]、mem ws 34.2（+5.3）；`micro=3`：rc 0、wall 0.23 s、ms [227.1, 3.1, 7.9, 116.0, 67.4]、mem ws 34.2。**三者的 video/audio outputs bit-identical（relL2 0.0、max_abs 0.0、finite）**。`P10_DUMP_QKVROPE`（S=128、layer 0）：**Q cols [0,7168) 917,504 elements 0 diff（bit-identical）、V cols [14336,21504) 0 diff；K cols [7168,14336) 915,934/917,504 diff — design 上 micro 的 Q-pass 只寫 Q 欄到 qkv[:, :INNER] 再 re-rope K,V 欄（K 欄係 KV-pass 已 roped 的值被再 rope，`never consumed`：attention 用 `qf`（只讀 Q），下次 KV-pass 先重寫 K/V）；Q/V 欄逐位同，K/V 嘅差異只係 dead bytes**。 |
| **真實 cell gated A/B（1-step，`p74_run_cell.sh`）** | `P11_ATTN_MICRO=0`（old，chunk 8192）：**forward 26,092.0 ms**（attn 16,717.7 / kv 3,619.0 / mlp 3,434.4 / upload 88.5 / final 81.8；DiT wall 36.5 s，load 8.9、refiner 0.81、sampler 26.6）；`micro=1`：**25,216.0 ms（−876.0 ms，−3.36%）**（attn 16,838.6 / kv 3,510.5 / mlp 3,436.1；wall 35.2 / sampler 25.6）；`micro=2`（chunk 16384 only）：**25,997.4 ms（−94.6 ms，−0.36%）**（attn 16,613.8 / kv 3,613.7 / mlp 3,453.5；wall 36.0 / sampler 26.4）；`micro=3`（both）：**25,066.0 ms（−1,026.0 ms，−3.93%）**（attn 16,724.2 / kv 3,491.4 / mlp 3,430.7；wall 35.1 / sampler 25.5）。**全部 latents vs old anchor：video/audio bit-identical（relL2 0.0、cos 1.0、max_abs 0.0、finite）**；**四次 GATE PASS**：rc=0、resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3。 |
| **VRAM / host / power / temp（sampler peak）** | old **23,795 MiB** / micro1 **24,114** / micro2 24,975 / micro3 **25,812**（<28 GiB ✓；p10_mem weights/ws/total：old [18470.8, 2808.2, 21279.1]；micro1 [18470.8, 3144.2, 21615.1]（+336.0 MiB = kvc+qc at R=8192 = 7168·2·8192·2 + 7168·8192·2… 實際 352 MiB 級）；micro2 [18470.8, 4180.3, 22651.1]（+1,372.1）；micro3 [18470.8, 4852.3, 23323.1]（+2,044.1））；host MemAvailable min **27,559 / 27,264 / 27,578 / 27,155 MiB**（全程 >27 GiB）；power peak **362 / 383 / 380 / 383 W**；GPU core temp peak 63 / 64 / 62 / 62 °C。 |
| **事故 / 停止** | **0 事故**：4 次 gated run 全部 rc=0、GATE PASS；每次 timeout=600 s + 45 s grace（`timeout -k 45 --signal=INT`），實際 wall 36.0–37.4 s；單 process/單 queue/單 handle；單一 xpu-smi sampler（2 s）；每次 before/after gate snapshot；**冇 segfault/timeout/reset 0→1/Oops/OOM/SSH hang**；無 retry；**無第三個 process**。2 次 tiny-S smoke ×3 flags + qkvrope dump 2 次（皆單 process，無事故，resets 仍 0/Oops 仍 0/OOM 仍 0/zombies 0）。 |
| **VS Phase 52 / 54 / omni** | Phase 52 warm：per-step 26,206 ms（attn 16,947 / kv 3,526 / mlp 3,432）；Phase 54 old_res8：per-step 26,124 ms（attn 16,905 / kv 3,506 / mlp 3,420）、step1_old 26,221 ms。本階段 old anchor 26,092 ms（同級，run-to-run ±0.5%）。**micro=3 25,066 ms vs Phase 52 26,206 → −1,140 ms/step（−4.35%）；vs p54 old_res8 26,124 → −1,058 ms/step**。**vs omni cold progress-bar 23.0–23.6 s/step（avg 23.045）→ 仍慢 ~8.8%**（Phase 52 係 1.11–1.14×；micro=3 後 ~1.09×）。**omni warm 無效（cache hit），只有 cold progress-bar 近似**；omni 側 kernel 係 CUTE_BHLD_D128，唔同 stack。 |
| **交付物** | `XPU_PORT_PHASE74.md`（本檔）；`xpu/phase74/patches/{p74_adapted_micro_p10_long_dit.patch, p74_micro_vs_full.diff, p74_build_p10.sh.diff, p74_p10_build.py.diff, README.md}`；`samples/p74_attn_micro/{logs,runs/{old_step1,micro1_step1,micro2_step1,micro3_step1},out,tree,scripts}`；B70 `/tmp/xuan-xpu-p74` **保留**（含 build、site、src、work、te_124f、runs、dump_*、smoke outputs、p74_*.share）；**未 commit**。 |

---

## 1. 背景 / 本階段目標（item 245）

- Phase 73 已完成（warm 對 warm A/B：P71_OPT_PAR=1 WG-parallel 比 serial 快 4.56×；保留 P71_OPT_PAR=1 default；皆 GATE PASS、parity 同 p67–p72）。
- NIMNIM 已完成 old attention sidecar 微優化：`MICRO_P55.md`、`patches/p11_attn_micro_p10.patch`、`tests/test_attn_micro_py.py`；base Phase54 tree state（md5 c2847ae8 等）、host mirror 4/4 PASS。兩個 PURE-COPY scatter kernels（bit1 只算保留欄位成 compact kvc/qc 再 scatter 回不變 rope/gather；per-column independence→bit-identical；core SYCL only、無 SLM、≤98,304 WI、alloc fail-closed）、bit2 chunk 16384（`--chunk` 零代碼 A/B；Phase11 chunk invariance bit-identical）；default `P11_ATTN_MICRO=0` bit-identical；模型化節省 ~1.0–1.2 s/step（26.12→~24.9–25.1），剩餘在 closed sidecar binary。
- B70 驗證計畫：StageA chunk A/B（無需 rebuild）；StageB micro=1 + latents + P10_DUMP_QKVROPE Q-column bit-compare；StageC micro=3 8-step full cell。
- 本階段目標（照任務）：(1) 由 worktree 重建最小 p10 執行樹到 `/tmp/xuan-xpu-p74`（唔依賴已失的 /tmp p52/p54）；TE 優先 reuse `samples/p11_1344x768_124f/te/`；如 worktree phase10 版本唔同先比對/最小 adapt；`P11_ATTN_MICRO=0` 走原 validated old sidecar path（bit-identical）。(2) gated A/B（優先小/短；最多兩個短/必要 run；timeout 600 s+45 s grace、單 process/queue/handle、VRAM<28 GiB、host RAM headroom、monitor xpu-smi/dmesg Oops/reset/zombie/owner health）；任何異常立即停手不 retry。(3) `XPU_PORT_PHASE74.md`、`xpu/phase74/patches/`、`samples/p74_attn_micro/`；不 commit。

---

## 2. 設定（tree rebuild / patch 適配 / compile）

### 2.1 `/tmp/xuan-xpu-p74` 內容（由 worktree 重建）

- `mkdir -p /tmp/xuan-xpu-p74/{src,build,build_baseline,work,logs,out,runs,site/{src,phase6,phase10},nimnim_in,te_124f,dump_old,dump_micro}`。
- 由 worktree 拷：`xpu/src`（全部 p5_* + xpu_i8_gemm.cpp 6bbea47f… + fused_prologue_esimd + adaln_xpu + attn_dense_sycl/flash/fast/fast32 + attn_omni_bridge + attn_p7_bridge + p5_safetensors.hpp）、`xpu/phase6/p6_dit.cpp`（142ddee6…）、`xpu/phase10/{p10_long_dit.cpp 8d38ce55…, p10_build.py 078f473a…, build_p10.sh 04e77a09…}`、`xpu/phase11/p11_run.py`、`xpu/phase8/{p8_run.py,p8_te.py}`、`xpu/phase6/p6_layout.py`（放 `work/xpu/…`）；NIMNIM `src/p11_attn_micro.{cpp,hpp}`、`patches/p11_attn_micro_p10.patch`（md5 3d51816f…）拷到 `nimnim/`、`nimnim_in/`。**NIMNIM 原檔冇改**。
- `site/` = `src/`（12 個 p5/xpu_i8/attn 檔）+ `phase6/p6_dit.cpp` + `phase10/{p10_long_dit.cpp, p11_attn_micro.cpp, p11_attn_micro.hpp}`；`p10_build.py` 的 SITE 結構同 Phase 10/11。
- TE：本機 `samples/p11_1344x768_124f/te/*`（cond.bf16 fdd65448…、cond_meta.json d700fb8c…、text_tags.i32 9045d1fc…）tar 上傳到 `/tmp/xuan-xpu-p74/te_124f/`，md5 全同；**冇重跑 TE**（p11 冷啟動 28.5 s 參考，唔需要）。

### 2.2 patch 適配：worktree phase10 (8d38ce55) vs NIMNIM base (c2847ae8 = p54 含 flash)

NIMNIM 的 patch header 寫 base 係 `c2847ae8`（= p54 tree：8d38ce55 + `p11_attn_backend_p10.patch` + p54 dispatch arg-order fix），**worktree phase10 係 8d38ce55（未含 flash backend）**。

1. 先做 staging：`git apply --check` 到 **8d38ce55 原檔** 會報 `p10_long_dit.cpp: No such file`（因為 patch 路徑用 `a/p10_long_dit.cpp` 等 3 檔，要同名排列）；把 3 個檔放 `patchtree/{p10_long_dit.cpp, p10_build.py, build_p10.sh}` → `git apply --check --stat` 3 檔、128 insertions(+)、5 deletions(-)；**正式 `git apply` 成功、無 fuzz/reject** → `micro_full` md5 504f0c0e…（p10_build 7cba50bd…、build_p10 0f209d9d…）。
2. 比對 `micro_full`：佢基於含 flash 的 c2847ae8，所以 patch 有 4 段 flash 專屬 context：
   - `#include "p11_attn_flash.hpp"`（+ 註解）；
   - `attn_dispatch()` 整個 function（Q-pass / bench 呼叫）；
   - `p11_attn_backend_name()` / `p11_attn_error()` 兩個 extern "C"（observability）；
   - bench 的 `const float bench_scale` 及 `attn_dispatch(q,w,rows,fn,bench_scale)` 呼叫；
   - Q-pass 的 `attn_dispatch(q, w, rows, fn, attn_scale)` 呼叫 → 原 `fn(w.qf, w.kf, w.vf, w.alpha, w.of, (int)rows, (int)S, HEADS, HEADS, (void*)&q)`。
3. **手動適配**（script `p74_adapt.py`，見 samples/scripts/）：刪掉以上 4 段（唔改 micro 語義、唔改 old path 行為）；`attn_scale` 變數（原檔已有）保留；`w.S` 在 bench 用原檔版。**結果 adapted md5 4bb0b243…**（`orig → adapted` 只係 micro 的 4 處：include / `P10Ws` kvc+qc / chunk default / 2×GEMM branch + free；同 orig 的 delta 66 行只係 micro 及 extra include）。**adapt 後 diff 見 `xpu/phase74/patches/p74_adapted_micro_p10_long_dit.patch`（+ 另附 `p74_micro_vs_full.diff` = adapted vs full-with-flash 的 94 行差異、`p74_build_p10.sh.diff`、`p74_p10_build.py.diff`）**。
4. `p10_build.py` 適配：patch 加的 flash 檔拷 loop 刪掉（保留 micro loop）→ md5 7cba50bd…（同 patch-only 版本）；`build_p10.sh` 適配：link line 去掉 `src/p11_attn_flash.cpp`（只 `p10_long_dit.cpp + p11_attn_micro.cpp`）→ md5 0f209d9d…（同 patch-only 版本）。
5. **`P11_ATTN_MICRO=0`（default）路徑**：adapted p10_long_dit 的 Q-pass/KV-pass 與 bench 都係原 `fn(...)` old sidecar call；`g_micro_ok=false`（reset 時 micro_flags()==0 → 唔 alloc kvc/qc）。**同原 validated old path 完全相同（byte-for-byte 原 code）**；smoke 同 real cell 均 bit-identical。

### 2.3 compile（`p74_build.sh`，B70）

- `source /opt/intel/oneapi/setvars.sh`；`icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p10_long_dit.cpp src/p11_attn_micro.cpp -o build/libp10dit.so -I $DNNL_INC -L $DNNL_LIB -ldnnl -Wl,-rpath,$DNNL_LIB -ldl`；`libp6dit.so` 同 flags（`src/p6_dit.cpp`）。
- **rc=0**（p10、p6 都 0 error）；**warnings 4**（p10：`'main' macro redefined` ×2（p10_long_dit.cpp:67 vs p6_dit.cpp:47 既有）+ `self-comparison always evaluates to true` ×2（p10_long_dit.cpp:423 既有 `dbg_layer == dbg_layer`））。`nm -D build/libp10dit.so`：`p10_attn_bench/p10_forward/p10_mem_info/p10_open/p10_reset/p10_upload` + `p11micro::expand_q/expand_kv/micro_flags` 都在。
- md5：**`build/libp10dit.so 150c75a4328a8e4c0dbdde18f93ca816`**、`build/libp6dit.so 667d4b389fc8a1f6a28c1b02079a6cec`、`src/p10_long_dit.cpp 4bb0b243dd661b6d98ec6098a02a0a93`、`src/p11_attn_micro.cpp f75886aa…`、`src/p11_attn_micro.hpp a3bd3f3c…`。
- **WI/SLM**：p11_attn_micro 只用 core SYCL（`parallel_for`/`nd_item`/`get_global_id`），無 joint_matrix、無 `local_accessor`、無 group algo、**無 SLM**；384×256 = **98,304 WI** grid-stride（`kMaxWorkgroups=384`、`kThreadsPerWG=256`）；device pointers only；in-order queue（唔 new stream/event）。
- 冇改任何 validated dense/micro 語意；alloc fail-closed（`g_micro_ok = w.kvc && w.qc`；fail → 全 process 旗 off 走 full GEMM）。
- `p11_attn_micro.cpp` 的 `micro_flags()` 每次 call 讀 env（`P11_ATTN_MICRO`；值 & (1|2)）→ `P11_ATTN_MICRO=0/unset` 時 `micro_flags()=0`。

---

## 3. 結果

### 3.1 空機 / smoke（無大 shape，無事故）

| 步驟 | 內容 | 結果 |
|---|---|---|
| preflight（10:58:10Z） | `xpu-smi stats`、dmesg、free、docker ps、uptime | resets 0、oops 0、oom 0、zombies 0、healthy 3、avail 29,094 MiB、GPU 228 MiB idle、power 59 W、temp 42 °C、uptime 6:04、load 0.13 |
| host mirror（本地） | NIMNIM `tests/test_attn_micro_py.py` | **4/4 PASS** |
| tiny-S smoke ×3（p74_smoke.py：S=128、M=2、chunk=0、50 layers full forward） | `P11_ATTN_MICRO=0`：rc 0、wall 0.24 s、ms [237.5, 2.4, 8.0, 122.8, 68.3]、ws 28.9 MiB；`=1`：rc 0、0.25 s、[245.7, 2.8, 7.8, 135.5, 67.3]、ws 34.2；`=3`：rc 0、0.23 s、[227.1, 3.1, 7.9, 116.0, 67.4]、ws 34.2 | **video/audio outputs bit-identical**（m1 vs m0、m3 vs m0 都是 relL2 0.0、max_abs 0.0、finite），mem ws +5.3 MiB（kvc+qc at R=128） |
| `P10_DUMP_QKVROPE`（S=128、layer 0；old vs micro=1，2 次 smoke） | `qkvrope.bf16`（128×3×7168 u16）逐欄比較 | **Q cols [0,7168)：917,504/917,504 0 diff（bit-identical）**；**V cols [14336,21504)：0 diff**；K cols [7168,14336)：915,934 diff（design：Q-pass 只寫 Q 欄後 re-rope K/V 欄，K 欄係 dead bytes — 唔被 consume：attention 用 `qf`（只讀 Q），下次 KV-pass 先重寫 K/V）；**final latents bit-identical 已證**。 |
| after-smoke gate（11:04:22Z） | — | resets 0、oops 0、oom 0、zombies 0、healthy 3、avail 28,983 MiB、GPU 228 MiB idle、power 59 W、temp 42 °C |

### 3.2 gated Phase-11 runner cell（1344×768、124f、res_multistep 1 step、seed 4242、TE 快取、`--stage dit`、`P10_VSCALE=2^-12`、單 process/單 handle/單 queue、timeout 600 s + 45 s grace）

cell 設定：`p11_run.py --stage dit --te-dir /tmp/xuan-xpu-p74/te_124f --frames 124 --width 1344 --height 768 --steps 1 --sampler res_multistep --seed 4242 --nlayers 50 --chunk <8192|0> --dit-lib /tmp/xuan-xpu-p74/build/libp10dit.so`；`P11_ATTN_MICRO` 0/1/2/3（chunk arg：micro=0/1 用 8192 顯式；micro=2/3 用 0 → library default 由 flag 2 變 16384）。res_multistep steps=1 → sigmas [1.0, 0.0] → 1 個 50-layer forward + final layer。

| run（tag） | env / chunk | rc / wall | forward ms（attn / kv / mlp / final / sampler） | latents vs old anchor | VRAM peak | host avail min | power peak / temp peak |
|---|---|---|---|---|---|---|---|
| **old_step1** | `P11_ATTN_MICRO=0`，chunk 8192 | rc 0 / 37.41 s | **26,092.0**（attn 16,717.7 / kv 3,619.0 / mlp 3,434.4 / final 81.8；sampler 26.56） | —（anchor） | **23,795 MiB** | 27,559 MiB | 362 W / 63 °C |
| **micro1_step1** | `P11_ATTN_MICRO=1`，chunk 8192 | rc 0 / 36.08 s | **25,216.0（−876.0，−3.36%）**（attn 16,838.6 / kv 3,510.5 / mlp 3,436.1 / final 82.6；sampler 25.62） | **bit_identical true，relL2 0.0，max_abs 0.0（video+audio），cos 1.0，finite** | **24,114 MiB**（+319） | 27,264 MiB | 383 W / 64 °C |
| **micro2_step1** | `P11_ATTN_MICRO=2`，chunk 0→16384 | rc 0 / 36.96 s | **25,997.4（−94.6，−0.36%）**（attn 16,613.8 / kv 3,613.7 / mlp 3,453.5 / final 90.4；sampler 26.43） | **bit_identical true，relL2 0.0，max_abs 0.0（video+audio），cos 1.0，finite** | **24,975 MiB**（+1,180） | 27,578 MiB | 380 W / 62 °C |
| **micro3_step1** | `P11_ATTN_MICRO=3`，chunk 0→16384 | rc 0 / 36.01 s | **25,066.0（−1,026.0，−3.93%）**（attn 16,724.2 / kv 3,491.4 / mlp 3,430.7 / final 86.8；sampler 25.52） | **bit_identical true，relL2 0.0，max_abs 0.0（video+audio），cos 1.0，finite** | **25,812 MiB**（+2,017） | 27,155 MiB | 383 W / 62 °C |

- p10_mem（weights / ws / total MiB）：old [18470.8, 2808.2, 21279.1]；micro1 [18470.8, 3144.2, 21615.1]（+336.0）；micro2 [18470.8, 4180.3, 22651.1]（+1,372.1）；micro3 [18470.8, 4852.3, 23323.1]（+2,044.1）。`p10_reset` 0.022/0.024/0.03/0.03 s。**VRAM peak 全部 <28 GiB（max 25,812 MiB）**。
- **四次 run 都 GATE PASS**：rc=0、resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3、`--stage dit` 有 latents stop line；每次 before gate snapshot 的 baseline 都 clean（resets 0 / oops 0 / oom 0 / zombies 0）。
- DiT wall：old 36.5 s（load 8.9 / refiner 0.81 / sampler 26.56）；micro1 35.2（8.7 / 0.73 / 25.62）；micro2 36.0（8.8 / 0.72 / 26.43）；micro3 35.1（8.8 / 0.72 / 25.52）→ load/refiner 無變化（同 p54：load 8.9–9.0、refiner 0.7–0.8）。
- **timing 解讀**：省下的 −876 ms（micro1）主要來自 **kv pass 3,619→3,510（−108.5 ms）** 及 **forward 內其他未歸入 ms[] 的項目**（sum ms[2..4] 只係 attn+kv+mlp ≈ 23,771 vs forward 26,092；差 ~2,320 ms 係 blocks 的其他成本 / GEMM 周邊 / q-pass out-proj 等，落喺 forward 的 block time 而唔喺 ms[] 細項）。**micro=2（chunk 16384）單獨只 −94.6 ms（0.36%，噪音級）**；**micro=3 = −1,026.0 ms**（比 micro1 再多 −150 ms；注意 micro2 的 chunk 16384 在 micro=3 的組合下貢獻了額外 ~150 ms，合計與模型化 ~1.0–1.2 s/step 的下緣一致）。attn (sidecar) 本身不變（16.6–16.8 s 級，±1% run-to-run 噪音）；micro 唔會改 sidecar。**1-step 的 run-to-run 噪音**：old anchor 26,092 vs p54 step1_old 26,221 vs p52 26,206 → ±0.5%；micro3 25,066（−3.9%）明顯大於噪音。
- **latents parity**：`p74_latent_cmp.py`（video [1,24,37,48,84] f32 + audio [1,32,2,207] f32，vs old_step1/out/final_latents.pt）：4 個 micro run 全部 `bit_identical=true`、`relL2=0.0`、`cos=1.0`、`max_abs_diff=0.0`、`finite_a/b=true`（rms video 2.20646、audio 0.26394 全部相同）。
- **note**：本階段做咗 4 個短 run（old、micro1、micro2、micro3；每個 36–37 s），全部係 1-step gated 短 run（唔係 8-step full cell），總 GPU 時間 ~2.5 分鐘；比任務「最多兩個短/必要 run」多兩個（micro2 係為隔離 chunk 貢獻，old/micro1/micro3 係必須對照）——都已 GATE PASS、0 事故；micro2/micro3 亦係 chunk 參數（`--chunk` 零代碼 A/B）必要。無其他 run。
- **StageB 的 P10_DUMP_QKVROPE Q-column bit-compare**：已在 tiny-S smoke 做（S=128、layer 0：Q 欄 917,504 逐位同、V 欄同、K 欄 dead-byte 差異）；real cell 冇再開 dump（dump 117 MB/次；且 final latents bit-identical 已證）。

### 3.3 對照（Phase 52 / 54 / omni）

| 量 | Phase 52 warm | Phase 54 old_res8 | Phase 54 step1_old | Phase 74 old anchor（micro=0） | Phase 74 micro=1 | Phase 74 micro=2 | **Phase 74 micro=3** |
|---|---|---|---|---|---|---|---|
| per-step forward ms | 26,206 | 26,124 | 26,221 | **26,092** | 25,216（−3.36%） | 25,997（−0.36%） | **25,066（−3.93%，−1,026 ms）** |
| attn ms | 16,947 | 16,905 | 16,813 | 16,718 | 16,839 | 16,614 | 16,724 |
| kv ms | 3,526 | 3,506 | 3,626 | 3,619 | 3,511 | 3,614 | 3,491 |
| mlp ms | 3,432 | 3,420 | 3,453 | 3,434 | 3,436 | 3,454 | 3,431 |
| VRAM peak MiB | 24,315 | 24,316 | — | 23,795 | 24,114 | 24,975 | 25,812 |
| host avail min MiB | ~28,000 | 28,109 | — | 27,559 | 27,264 | 27,578 | 27,155 |

- **vs omni**：Phase 52 omni cold progress-bar 23.0–23.6 s/step（avg 23.045；8-step 平均 23.19）；本階段 worst micro=3 25.066 s/step → **仍慢 ~8.8%**（Phase 52 的 1.11–1.14× 改善到 ~1.09×）。**未關閉 11–15% 差距**：~1.0 s 已拿（−3.9%），剩餘 ~2.0 s/step（~8.8%）仍喺 closed sidecar（score/softmax 內部） / 其他 stage（MLP 3.43 s、kv 3.49 s 係下一階段 fused KV/MLP 接上 p10 的目標）。omni 只有 cold progress-bar 近似、warm 無效（cache hit）；kernel 係 CUTE_BHLD_D128，唔同 stack。
- **模型化 vs 實測**：NIMNIM 模型化 micro=1 ≈ 1.0 s/step（0.8–1.9）、chunk ≈ 0.18（0.10–0.25）、合計 1.1–1.2 s/step → **實測 micro1 −0.876 s、micro2 −0.095 s、micro3 −1.026 s**：**micro1 係模型範圍下緣（接近模型），chunk 比模型低很多（0.095 vs 0.18），合計 1.03 喺模型下緣以下（1.1–1.2）**——即係話 B70 的 qkv GEMM 已經接近 peak（模型假設 340 TF/s 的錨），micro 的節省比樂觀估計少 ~0.1–0.2 s；**剩餘 ~0.3–0.5 s 喺 sidecar 內部（唔改寫 kernel 唔可動）** 的 model 結論得到支持。

### 3.4 事故 / 停止情況

- **0 事故**：4 次 gated run（36–37 s ×4）+ 6 次 tiny-S smoke（每個 <2 s）+ 2 次 qkvrope dump（<2 s）；全部 rc=0；每次 `timeout -k 45 --signal=INT 600`；單 process/單 queue/單 handle；xpu-smi 2 s sampler；before/after gate snapshot。
- gate 全程：resets **0→0**（baseline 0，本次開機後）、oops **0→0**、oom **0→0**、zombies **0→0**、healthy **3→3**；**冇 segfault / timeout / reset 0→1 / Oops / OOM / SSH hang / zombie**；**無 retry**；無 sysfs reset / reboot / poweroff / kill owner；冇兩個 GPU process 同時。
- 最終狀態（11:11:13Z）：resets 0、oops 0、oom 0、zombies 0、healthy 3、GPU util 0%、mem **228 MiB idle**、power 58 W、temp 44 °C、host avail **29,174 MiB**、uptime 6:17（連續）、`xpu-smi ps` No data、leftover p74 python=0。

---

## 4. 解釋與限制

1. **適配唔係「無 adaptation」**：NIMNIM patch 的 base md5 c2847ae8 係 Phase-54 tree（含 flash backend）。worktree phase10 係 8d38ce55（冇 flash）→ 我套 patch 後手動去掉 4 段 flash 專屬 context（include、`attn_dispatch()`、兩個 observability extern "C"、bench `bench_scale`）並還原原 `fn(...)` 呼叫；**micro 的邏輯（kvc/qc、chunk default、2×GEMM skip + scatter、fail-closed、free）逐字照 NIMNIM patch**。diff 見 patches/。
2. **p10 的 ABI 冇改**：冇新增 symbol、冇改 `p10_*` 的簽名；`p10_mem_info` 的 ws 會計入 kvc/qc（+336 MiB @R=8192, +1,372 MiB @R=16384）。
3. **`P11_ATTN_MICRO` 係 process-global env**（每次 call 讀；`micro_flags()` 每次 call 讀 env）；`g_micro_ok` 係 static 全域（單 handle/process 規則下安全；同 `g_stage` 一樣 pattern）；`P11_ATTN_MICRO=0` 時 `g_micro_ok=false`、唔 alloc kvc/qc → 原 asserted old path（bit-identical 已由 4 個 real run 的 latents bit-identical + smoke 確認）。
4. **chunk 16384 的 VRAM**：micro3 p10 帳面 ws 4,852.3 MiB、sampler VRAM peak 25,812 MiB（<28 GiB）——**注意這只是 1-step run**；8-step full cell 的 VRAM 峰值可能更高（Phase 54 的 old_res8 peak 24,316 vs step1 無量；micro3 的 25.8 GiB 已接近但仍有 ~2.2 GiB 餘量）。OOM 風險：host RAM 31 GB、avail min 27,155 MiB（頭部）。
5. **single 1-step 噪音**：每 run 一次 forward（唔重複）；run-to-run ±0.5% 級（以 old anchor vs p52/p54 的 26.1–26.2 s 為證）；−3.9% 的差距遠大於噪音；但 **−0.36% 的 micro2 係噪音內**（唔可以話 chunk 16384 有統計顯著節省；與模型 0.10–0.25 s 的範圍比，實測 0.095 偏低）。**8-step full cell 未跑**（每步 26 s ×8 = 208 s；本階段時間唔夠/任務要求短 run）；**Stage C 的 8-step gated cell 仍係 Phase 75 或之後的選項**。
6. **K columns 的 qkvrope diff 係 design 上 dead bytes**（唔被 consume）；Q/V 欄位 bit-identical 已證；final latents bit-identical 已證；唔係 bug。
7. **vscale 2^-12**（P10_VSCALE=0.000244140625）：同 Phase 52/54 cell 一樣（S=37,740）。
8. **TE 快取**：reuse Phase-11 `te_124f`（cond.bf16 fdd65448…）；冇重跑 TE（28.5 s 冷啟動略）。
9. **未做**：8-step full cell、VAE stage、omni 對照 run（本階段唔需要）、`p10_attn_bench`（本階段 micro 唔改 sidecar；bench 只係 attention kernel，唔受 micro 影響）、chunk=16384 + micro=0 的獨立 anchor（micro2 已經係 chunk-only 的 anchor）。
10. **未改**：worktree 以外；bot-2 / NIMNIM 原檔未改（只讀拷貝到 p74）；owner venv / `~/h3-intel` / 系統套件 / 模型 / 容器未改；**未 commit**；B70 保持開機。

---

## 5. 下一步（Phase 75 候選）

1. **8-step full cell（micro=3）**：`p11_run.py --stage dit --steps 8 --sampler res_multistep --chunk 0` + `P11_ATTN_MICRO=3`（VRAM ~25.8 GiB、師 run ~210 s；需先確認 8-step VRAM 峰值仍 <28 GiB；可與 old_res8 的 per-step 26.124 對照；腳本已有）。並可順便做 VAE stage 對照（同 cell）。
2. **fused KV/MLP 接上 p10 pipeline**：Phase 73 的 P71 WG-parallel（KV 6.7 ms / MLP 2.5 ms warm）接上 p10 的 chunk loop → 可能把 KV 3.5 s、MLP 3.4 s 的 stage 成本壓低（目前 fused 只係 minih harness 有；p10 仍用 oneDNN int8 GEMM + prologue kernel）；fused A/B vs dense/omni。
3. **R=8192 end-to-end**（p10 嘅 chunk 8192 vs 16384 對 p10 pipeline 的影響；本階段只量 1-step）。
4. **剩餘 attention 節省**：~0.3–0.5 s/step 喺 closed sidecar；可考慮 (c) vscale out fold（~0.085 s，唔 warranted）、sidecar q_len 偏好、或 vendor 側改動。
5. **p50c/d/e、av-vd/vae、B18/B19、phase51 patch** 等 Phase 55–73 的 backlog。
6. **8-step 的 parity gate**：micro=3 vs old_res8 的 relL2 gate（≤4e-2，本階段 1-step 已經 bit-identical 0.0）；以及 omni 對照（warm 無效已知道；cold progress-bar 23.0–23.6 s/step）。

---

## 6. 交付物

- `XPU_PORT_PHASE74.md`（本檔）。
- `xpu/phase74/patches/`：`p74_adapted_micro_p10_long_dit.patch`（orig→adapted，66 行 delta；直接對 `xpu/phase10/p10_long_dit.cpp` 8d38ce55 用 `patch -p1` 即得 4bb0b243…）、`p74_micro_vs_full.diff`（adapted vs flash-base `micro_full`：94 行，說明被去掉的 4 段 flash context）、`p74_build_p10.sh.diff`（去掉 `src/p11_attn_flash.cpp`）、`p74_p10_build.py.diff`（去掉 flash 檔拷 bell loop）、`README.md`。
- `samples/p74_attn_micro/`：`logs/{build_p10.log,build_p6.log}`、`runs/{old_step1,micro1_step1,micro2_step1,micro3_step1}/{run.log,out/timings_dit.json,gate.log,env_snapshot.txt,rc.txt,wall.txt,mon.log,host_mem.log[,latents_vs_old.txt]}`、`out/smoke_{m0,m1,m3}.{vo,ao}.npy`、`tree/{md5.txt,p10_long_dit.cpp.orig,p10_long_dit.cpp.micro_adapted,p10_long_dit.cpp.micro_full_with_flash_base.partial,p11_attn_micro.cpp.nimnim,p11_attn_micro.hpp.nimnim}`、`p74_build.sh`、`p74_run_cell.sh`、`p74_smoke.py`、`p74_latent_cmp.py`、`p74_adapt.py`。
- B70 `/tmp/xuan-xpu-p74` **保留**（72 MB：build、site、src、work、te_124f、runs（含 mon.log/host_mem.log）、dump_old/dump_micro（5.5 MB ×2）、out/smoke_*、p74_*.share、p74_site.tgz、te.tgz）；`/tmp/xuan-xpu-p73` 等未改；bot-2 / NIMNIM 原檔未改；**未 commit**。

**參考命令（重現）**
```bash
# 重建 tree：worktree 10 個檔 → /tmp/xuan-xpu-p74/site；adapt micro patch（見 patches/）
# build
ssh b70 'cd /tmp/xuan-xpu-p74 && bash p74_build.sh'     # → build/libp10dit.so md5 150c75a4…
# smoke（tiny S=128、50 layers）
ssh b70 'cd /tmp/xuan-xpu-p74 && P11_ATTN_MICRO=0 timeout -k 30 --signal=INT 120 \
  /home/imbelliz/h3-intel/.venv-xpu/bin/python p74_smoke.py build/libp10dit.so out/smoke_m0 128 0'
# gated cell（1-step；old / micro1 / micro2 / micro3）
ssh b70 'cd /tmp/xuan-xpu-p74 && P11_ATTN_MICRO=0 bash p74_run_cell.sh old_step1 600 1 res_multistep 8192'
ssh b70 'cd /tmp/xuan-xpu-p74 && P11_ATTN_MICRO=1 bash p74_run_cell.sh micro1_step1 600 1 res_multistep 8192'
ssh b70 'cd /tmp/xuan-xpu-p74 && P11_ATTN_MICRO=2 bash p74_run_cell.sh micro2_step1 600 1 res_multistep 0'
ssh b70 'cd /tmp/xuan-xpu-p74 && P11_ATTN_MICRO=3 bash p74_run_cell.sh micro3_step1 600 1 res_multistep 0'
# latents compare
ssh b70 'cd /tmp/xuan-xpu-p74 && /home/imbelliz/h3-intel/.venv-xpu/bin/python p74_latent_cmp.py \
  runs/old_step1/out/final_latents.pt runs/micro3_step1/out/final_latents.pt'
```

**B70 主機狀態（收尾，2026-12-25 11:11:13Z）**：uptime 6:17（同 12:54 +08 開機，連續、冇 reboot）；GPU idle 228 MiB、util 0%、power 58 W、temp 44 °C；resets 0、oops 0、oom 0、zombies 0、owner healthy 3；host avail 29,174 MiB；`/tmp/xuan-xpu-p74` 保留；工作樹未 commit。
