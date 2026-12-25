# XPU 第五十六階段：B70 compile/fix xpu-dit-perf-opt + p10 fused patch（**partial**：default-off bit-identical 已驗、fused parity not measured、1 次 B70 engine reset）

日期：2026-12-25（CST 07:0x；UTC 23:0x 2026-12-24）· 工作樹：`xuan-xpu-port`（**未 commit**）· B70 `/tmp/xuan-xpu-p56`（**保留**）· `/tmp/xuan-xpu-p54`、`/tmp/xuan-xpu-p52` 未改 · bot-2 / NIMNIM 原檔未改（唯讀拷貝到 `perf_opt_ref/`）· 未改 owner venv／`~/h3-intel`／系統套件／模型 · 未停/重啟 owner 容器 · 未 commit。
本階段環境：B70 Arc Pro B70、oneAPI DPC++ 2026.2.1、dnnl 2026.1.1、g++ 13.3.0。

> **重要：本階段發生 1 次 B70 xe engine reset（resets 1 → 2）**：fused small harness 的 **host reference 呼叫**（harness bug：把 device USM 的 `DitLayerWeights` 傳給 host `ref_kv_projection`）→ host SIGSEGV → 殘留 in-flight device 工作 → xe bcs engine reset。coordinator 決議 **(a) 停止所有 GPU 工作、本階段不再重試（包括 corrected harness）**。**fused parity 未量測**。詳見 §5/§6。

**本階段一句話**：先照 Phase 55 的錯誤訊息把 `xpu-dit-perf-opt` 的 3 個 `qkv_out` undeclared icpx error 修好（`launch_qk_rmsnorm_rope_gather_tile` 加 `__hip_half* q_out` 參數；另修掉 `launch_fused_final_gather_linear` 多出的匿名參數）；再發現 bot-2 最新 `p10-dit-fused-integration.patch` **結構性壞掉**（重複 signature 行、KV/MLP pass 的 `for (r0 …)` 開頭被吃掉、stray lines、`g_p10.push_back(c)` 重複 → 對 p54 p10 source 套上後 icpx 20+ errors），我重寫成正確版（`p56_corrected_p10_fused_integration.patch`；並修掉 bot patch 把 `w.mod_row + r0` 連同 `row_offset=r0` 一起傳（雙重 offset）的問題）；把兩個 wrapper 真正接到 `detail_kernels::*` device kernels（B13 接線，內部 tile 到每 launch ≤98,304 WI）；修 kernel 1 對 `mod_row < 0` 的 OOB（validated kernel 係 skip AdaLN，非 quantized zeros）；`libp10dit.so` **build rc=0**（md5 `1f3ee34e…` 最終 / `f143c811…` 為預設路徑用）、**g++ host tests 55/55 PASS**。**gated default-off cell（1-step, 1344×768 124f, res_multistep, seed 4242, TE cached, `--stage dit`）rc=0：latents 與 Phase 54 baseline bit-identical（video/audio relL2 0.0、檔 md5 相同 `61339235…`）、forward 26.113 s、attn 16,744 / kv 3,615 / mlp 3,435 ms、VRAM peak 23,895 MiB、gate clean（resets 1→1、oops 0、oom 2、zombies 0、healthy 3）**。之後 fused 小 harness（R=4, Sp=64, 真 dims, synthetic）**SEGFAULT in host `ref_kv_projection`（harness bug）→ engine reset 1→2**；停手。**fused-vs-dense relL2 gate 未量測**；Phase 57 再做（corrected harness 或 standalone fused-vs-validated harness）。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **base tree** | `/tmp/xuan-xpu-p56`（從 `/tmp/xuan-xpu-p54` 拷 `site`/`src`/`work`/`te_124f`；`/tmp/xuan-xpu-p54`、`/tmp/xuan-xpu-p52` 未改）。`site/phase10/p10_long_dit.cpp` orig md5 `c2847ae8303851bd4fa48a752336cc5f`（= p54 validated）。bot-2 `xpu-dit-perf-opt` + `p10-dit-fused-integration.patch` 唯讀拷貝到 `perf_opt_ref/`（md5：hpp `b3344852…`、cpp `536bcc93…`、test `c54e2e5a…`、patch `69b649bc…`）。**未改原檔、未 commit**。 |
| **xpu-dit-perf-opt compile（Phase 55 殘留錯誤）** | 重現：`icpx -fsycl -std=c++20 -fsyntax-only -I include src/dit_perf_opt.cpp` → **rc=1，3 errors `qkv_out` undeclared**（kernel 3 body 寫 `qkv_out[...]`，但 signature 只有 `k_out`/`v_out`；係 bot-2 原檔既有）。**修**：`launch_qk_rmsnorm_rope_gather_tile` 加 `__hip_half* q_out`（header decl + def），3 個 Q 寫入改 `q_out` → **rc=0，0 errors**（剩 10 個 deprecated `get_pointer` warnings）。另修 `launch_fused_final_gather_linear` 定義多出的匿名 `int32_t` 參數（與 header 不符的 overload，link 不到）。patch：`p56_fixes_dit_perf_opt.hpp.patch`、`p56_fixes_xpu-dit-perf-opt.patch`。 |
| **B13 接線（wrapper → device kernels）** | bot-2 嘅 wrappers 仍然 call **host** `ref_kv_projection` / `ref_mlp_swiglu`（device USM pointer 會 page-fault）→ 我把 `launch_fused_kv_projection` / `launch_fused_mlp_swiglu` 改為 call `detail_kernels::*`（prologue tile → qkv gemm tile → qk rmsnorm/rope/gather tile；mlp: prologue → fused mlp swiglu tile），**內部 tile**：gemm tile = 98304/21504 = **4 rows**、rope gather tile = 98304/56 = **1755 rows**；prologue WI=R（1 WG/row，SLM 5376*4+256*4=22.5 KB）、mlp swiglu WI=R（1 WG/row，SLM ffn*4+g*4+ffn = 72.7 KB）；`w_up = wfc1.weight + ffn*hidden`、`w_up_scale = wfc1.scale + ffn`（fc1 combined gate/up 佈局）。device scratch（`sycl::malloc_device` + free）發生在 wrapper 內。**修 kernel 1 的 `mod_row < 0` OOB**：validated `fused_prologue_esimd.cpp` MODE=2 對 `mr<0` 係 **skip AdaLN modulation**（RMSNorm*norm_w only），bot 的 device kernel 卻 `(size_t)mr*K` 讀 shift/scale table → OOB read（p10 `expand_mod_rows` 係填 -1）；已改成 validated semantics。**注意：host `ref_kv_projection` / `ref_mlp_swiglu` 對 `mr<0` 係「quantized zeros」— 與 validated kernel 不一致**（review3 C5 的「validated ref convention」宣稱不正確）→ 記為 finding。 |
| **p10 fused patch（bot-2 最新）** | `patch --dry-run -p0` **clean**（7 hunks，全部 offset 3–49、無 fuzz）→ 實套 → **icpx 20+ errors**：重複 `p10_block` signature 行（`redefinition of 'variant'`）、KV pass 的 `for (int64_t r0 = 0; r0 < S; r0 += R) {` 被吃掉（`S`/`R`/`t0`/`shift_msa` undeclared）、MLP pass 的 `for` 相同、fail-closed 分支有 stray `tm->mlp_ms += …; return true;`、`p10_open` 重複 `g_p10.push_back(c)`。→ **我重寫** `p56_corrected_p10_fused_integration.patch`（對 p54 orig，`patch -p1` clean，結果 md5 `4599b268…`）：KV/MLP 各自保留 validated loop 為 `else` 分支、fused 分支只加 toggle 判斷；`cfg = pcfg ? *pcfg : p10_perf_opt_cfg()`；`dlw = block_weights_view(bw)`；`launch_fused_kv_projection(..., w.mod_row, …)`（**全域 mod_row，唔係 `w.mod_row + r0`**，因 wrapper/ref 用 `mod_row[row_offset + r]`）；`launch_fused_kv_projection` 傳 `vscale`；`p10_block` 回 bool；`p10_forward` 失敗即 `return -1`（fail-closed）；`p10_open` 加 `p10_weight_resident_stage` budget check（單次 push_back）。`P10_USE_FUSED_*` **預設 false**（env only）→ off path 不變。 |
| **p56 build（libp10dit.so）** | `bash build_p56.sh /tmp/xuan-xpu-p56`（icpx -fsycl -O3 -std=c++20 -fPIC -shared -fno-strict-aliasing -I src -I include -I include/xpu_dit_perf_opt -I dnnl/2026.1/include src/p10_long_dit.cpp src/p11_attn_flash.cpp src/dit_perf_opt.cpp -L dnnl/lib -ldnnl -ldl）→ **rc=0、0 errors**。`libp10dit.so` md5：**`1f3ee34e2c4f7e653a1572f47e82e814`**（最終：含 wiring + mr<0 fix）；`f143c811957e36dbedacf5f8f03b0855`（pre-wiring，**default-off cell 用嘅**）。warning 同 p54（`main` macro redefined ×2、self-comparison ×2）+ deprecated `barrier`/`get_pointer`。**`P11_ATTN_BACKEND` default old 不變**（validated path）。 |
| **host tests（g++，B70）** | `tests/test_dit_perf_opt.cpp` 自身原本都 compile 唔過（`std::string`→`const char*` ×2、`kRmsEps` undeclared、`launch_fused_kv_projection` 少 `vscale` 參數 ×2）→ `p56_fixes_test_dit_perf_opt.patch`。之後 **passed=55 failed=0 skipped=0**（pre-wiring 與 post-wiring 各跑一次都 55/55）。 |
| **gated default-off cell（B70 GPU）** | `runs/step1_defaultoff`（`p56_run_cell.sh step1_defaultoff 700 1 res_multistep`：1344×768、124f、res_multistep、**1 step**、seed 4242、TE cached、`--stage dit`、chunk 8192、P10_VSCALE=2^-12（0.000244140625）、P10_USE_FUSED_* unset = off、單 process/timeout --signal=KILL/snapshots）。**rc=0**；DiT wall 37.27 s（load 9.00、refiner 0.73、sampler 26.53）；**forward 26,113 ms（per-step 26.113 s）**、attn 16,743.7 / kv 3,615.3 / mlp 3,435.3 / embed 178.5 / upload 106.2 / final 81.5 ms；p10_mem [18470.8, 2808.2, 21279.1] MiB。**latents vs Phase 54 `step1_old`：video relL2 0.0 bit_identical true；audio relL2 0.0 bit_identical true；final_latents.pt md5 `61339235e15960e326bb6a9b008324d6` == p54 baseline（byte-identical）**。**VRAM peak 23,895 MiB（<28 GiB）**、host MemAvailable min 28,377 MiB。**gate：resets 1→1、oops 0→0、oom 2→2、zombies 0→0、owner healthy 3**。 |
| **fused reachability（設計 + 靜態）** | default chunk **R=8192**：KV wrapper cap `R*ceil(inner/8)=7,340,032 > 98,304` → **fail-closed**（訊息「kv: R*ceil(inner/8)=… exceeds 98,304 WI cap; reduce chunk_rows」）；MLP cap `R*ceil(ffn/8)=14,680,064` → fail-closed。可達需 **R ≤ 109（KV）/ R ≤ 54（MLP）**。device kernel 本身的 WI：prologue WI=R、qkv gemm WI=R*21504（→ R≤4，需 tile；已做）、rope gather WI=R*56（→ R≤1755；已做）、mlp swiglu WI=R（1 WG/row，但單 work-item 做 ffn×hidden×2+… 極慢）。→ 即使可達，scalar kernels 係極慢（數分鐘–數十分鐘/step 級）——未在 p10 runner 上試。 |
| **fused small harness（B70 GPU）** | `work/xpu_p56_fused_small_test`（R=4, Sp=64, 真 dims 5376/7168/14336, synthetic data, icpx -fsycl）：**2.4 s 後 SEGFAULT**（`segfault at ffffeaab54dfd600 ip 0x409fdf`），1 s 後 **xe `Engine reset: engine_class=bcs`**、`Faulted Address: 0x0000c001ffd40000`、`FaultLevel 4`。**根因（靜態、addr2line 0x409fdf）**：`xpu_dit_perf_opt::ref_kv_projection` —— harness line 125 把 **device-USM 的 `dlw`**（`d_wqkv`/`d_sfc…`）直接傳給 host `ref_kv_projection`，host 讀 device USM 位址 → CPU segfault。fused KV wrapper 已在 segfault 前 `q.wait()` 返回（segfault 係之後嘅 host ref call）；**唔係 fused kernel 本身 fault**（faulted 地址同 baseline 嘅 host-segfault reset 相同；一樣 pattern）。**stdout buffered → 冇任何 harness 輸出、冇 parity numbers**。 |
| **事故 / 停止** | **1 事故**：fused harness segfault → **resets 1 → 2**（baseline 已變 2，唔再係 1）；oops 0→0；oom-kill 2→2；zombies 0→0；owner healthy 3；uptime 連續（up since 2026-12-22 16:40，**無 reboot/poweroff**）；無 SSH hang。**之後停止所有 GPU work（coordinator 決議 (a)：本階段不再重試，包括 corrected harness）**。 |
| **收尾狀態** | GPU **idle 228 MiB**（xpu-smi stats；經歷短暫 415 MiB transient 後回落）；`xpu-smi ps` no data；無 residual GPU/probe process；zombies 0；owner containers healthy 3（open-webui、artex-postgres-1、artex-docker-socket-proxy-1；另 artex-gateway/artex/juice-shop Up）；resets **2**；Oops 0；OOM-kill 2；host MemAvailable ~30 GiB；uptime 連續。 |
| **未完成（blocker → Phase 57）** | **fused-vs-dense relL2 gate 未量測**（corrected harness：host copy `DitLayerWeights` 俾 ref、device dlw 只俾 device wrapper；或 standalone fused-vs-validated kernel harness）；fused 內部 tiling 令 chunk 8192 可達 + 效能；fused kernel 3/4 精度 vs validated（validated qk-rope 有 bf16 中間 rounding、convrot radix-4 vs kernel radix-2、validated fc1 GEMM 輸出 bf16-rounded、kernel 用 f32 重算）；`ref_*` 與 validated 的 `mr<0` 語義差；attention 重設計或回 old 135.4 TFLOP/s；p50c/d/e、B18/B19、phase51-integration 對真 tree、全模組 GPU parity。 |
| **交付物** | `XPU_PORT_PHASE56.md`（本檔）；`xpu/phase56/patches/` ×4；`samples/p56_dit_perf/{logs,out,runs,xpu_p56_fused_small_test.cpp}`；**B70 `/tmp/xuan-xpu-p56` 保留**（含 build/、logs/、runs/step1_defaultoff/、work/、patches/、perf_opt_ref/、nimnim-module 修正檔、`build_p56.sh`、`p56_run_cell.sh`）；**未 commit**。 |

---

## 1. 背景 / 本階段目標（item 190）

- Phase 55 收尾：`xpu-dit-perf-opt`（bot-2 review3）仍 3 個 icpx errors（`qkv_out` undeclared ×3），需 B70 compile + fused-vs-dense relL2 gate（B13 未解）。
- bot-2（外鄉人）已更新 `/home/node/.orca/bots/bot-2/xpu-dit-perf-opt/`（真 SYCL device bodies + review3 fixes）與 `p10-dit-fused-integration.patch`（聲稱 exact apply verified；沒有 compiler/patch）。
- 本階段（照任務）：(1) `/tmp/xuan-xpu-p56` + compile `xpu-dit-perf-opt` / p10 fused patch，修 icpx errors；(2) gated 驗證：先 default-off bit-identical vs Phase 54 baseline，安全/時間允許才測 fused（chunk_rows ≤109 KV / ≤54 MLP）；(3) 文件/交接。

環境：B70 `ssh b70`，`source /opt/intel/oneapi/setvars.sh`（oneAPI 2026.2.1、dnnl 2026.1.1），owner venv `/home/imbelliz/h3-intel/.venv-xpu/bin/python`（torch 2.15.0+xpu）唯讀；模型/tokenizer 唯讀。

---

## 2. 工作樹 / patch / compile 結果

### 2.1 `/tmp/xuan-xpu-p56` 內容（B70，保留）

- `site/phase10/p10_long_dit.cpp`（`p10_long_dit.cpp.orig` 係 p54 validated，md5 `c2847ae8…`；套我 corrected patch 後 md5 `4599b268…`）、`p11_attn_flash.{cpp,hpp}`、`attn_flash_ref.hpp`、`p10_long_dit.cpp.orig`；`site/src`（`site_src_orig_backup/`）；`site/phase6/`、`site/phase8/`。
- `perf_opt_ref/`：bot-2 唯讀拷貝（tar `bot2_perfopt_p56.tgz` md5 `19484d9d…`）—— `xpu-dit-perf-opt/`（include/, src/, tests/, docs, CMakeLists）與 `p10-dit-fused-integration.patch`；原本檔唔變（`*.bot2_orig` 係我改之前嘅備份）。
- `include/xpu_dit_perf_opt/dit_perf_opt.hpp`（我的 fixed header）；`src/dit_perf_opt.cpp`（我的 fixed cpp，同 `perf_opt_ref/.../src/dit_perf_opt.cpp` 一樣，md5 `601616a1…`）；`src/p10_long_dit.cpp`（= site）。
- `build/`（`libp10dit.so`、`build.log`）；`build_p56.sh`（build 指令）；`p56_run_cell.sh`（gated cell runner）；`work/`（`xpu_p56_fused_small_test.cpp`、`dit_perf_opt_test` 等）；`patches/`；`logs/`；`runs/step1_defaultoff/`。
- 未改 `/tmp/xuan-xpu-p54`、`/tmp/xuan-xpu-p52`、bot-2、NIMNIM 原檔；未 commit。

### 2.2 xpu-dit-perf-opt 的 icpx 結果與修正（`p56_fixes_*`）

| 輪 | 命令 | 結果 |
|---|---|---|
| r0 | `icpx -fsycl -std=c++20 -fsyntax-only -I include src/dit_perf_opt.cpp` | **rc=1**，3 errors：`use of undeclared identifier 'qkv_out'`（1137/1139/1145）；10 warnings deprecated `get_pointer` |
| r1（加 `q_out` param） | 同上 | **rc=0**，0 errors，10 deprecated warnings |

修正內容（`p56_fixes_dit_perf_opt.hpp.patch`、`p56_fixes_xpu-dit-perf-opt.patch`）：
1. `launch_qk_rmsnorm_rope_gather_tile` header/def 加 `__hip_half* q_out`（body 3 個 Q 寫入 `qkv_out[...]` → `q_out[...]`；Q 要寫去 scratch d_q，K/V 去 persistent；kernel 原本寫 `qkv_out` 但冇參數 → undeclared）。與 host `ref_kv_projection` 的 q_out/k_persistent/v_persistent 契約一致。
2. `launch_fused_final_gather_linear` 定義第 932 行 `float* out, int32_t /*n*/, int32_t OUT` 多出匿名 `int32_t` → 同 header `float* out, int32_t OUT` 係唔同 overload（link 唔到）；刪番。
3. **B13 接線**：`launch_fused_kv_projection` / `launch_fused_mlp_swiglu` 唔再 call host `ref_*`（device USM page-fault），改 call `detail_kernels::*`（見 §2.3）；`queue& /*q*/` → `queue& q`。
4. **kernel 1 `mod_row < 0` OOB fix**（見 §2.3）。
5. `tests/test_dit_perf_opt.cpp` compile fixes（`p56_fixes_test_dit_perf_opt.patch`）。

### 2.3 B13 接線細節（device kernels，`detail_kernels::*`）

- `launch_fused_kv_projection`（device path）：device scratch `d_qi8 [R,hidden] int8`、`d_qscale [R] f32`、`d_qkv [R,21504] bf16`（`sycl::malloc_device` + `sycl::free`）；**tile**：`gemm_tile = 98304/21504 = 4`（qkv gemm kernel 的 WI = rows*21504 → 每次 ≤86,016）、`rope_tile = 98304/56 = 1755`（rope gather kernel WI = rows*56）。序列：`launch_fused_prologue_tile`(WI=R, nd_range R×(WG 1), SLM K*4+g*4=22.5 KB) → 對每個 gemm tile 叫 `launch_fused_qkv_gemm_tile` → 對每個 rope tile 叫 `launch_qk_rmsnorm_rope_gather_tile(q, d_qkv + r0*qkv, cosf + r0*48, …, w.qn, w.kn, q_out + r0*inner, k_persistent, v_persistent, vscale, rows, S, Sp, row_offset + r0, inner)`。→ `q.wait()`、free。回 `result->kernel_launches = launches`。
- `launch_fused_mlp_swiglu`（device path）：scratch `d_qi8 [R,hidden]`、`d_qscale [R]`、`d_fc1 [R,2*ffn]`；`launch_fused_prologue_tile` → `launch_fused_mlp_swiglu_tile(q, d_qi8, d_qscale, w_gate=w.wfc1.weight, w_gate_scale=w.wfc1.scale, w_up=w.wfc1.weight + ffn*hidden, w_up_scale=w.wfc1.scale + ffn, w.wfc2.weight, w.wfc2.scale, nullptr, delta_out, R, hidden, ffn, group)`（WI=R，1 WG/row，SLM ffn*4+g*4+ffn=72.7 KB；fc1 combined gate [0,ffn)/up [ffn,2ffn)）。
- **kernel 1 `mr<0` fix**：device prologue kernel 之前無條件 `scale_table[(size_t)mod_row[row_offset+r]*K + c]`；p10 的 `expand_mod_rows` 對 text/audio rows 填 **-1** → `(size_t)(-1)` OOB read。validated `fused_prologue_esimd.cpp` MODE=2 係 `if (mr >= 0) { v = v*(1+sc)+sh }`（skip modulation）。已改成 validated semantics（`mr<0` → RMSNorm*norm_w only，無 AdaLN，之後照樣 ConvRot+quant）。
- **finding**：host `ref_kv_projection` / `ref_mlp_swiglu` 對 `mr<0` 係「quantized zeros」（review3 C5 的 "validated ref convention"）——同 validated kernel **唔一致**。冇改 ref（避免動 oracle 語義）；記畀 Phase 57/owner。
- 其他已知語義差（未改，Phase 57 量）——device kernel 係 f32 版 reference-like 實作，唔係 validated exact math：kernel 3 QK RMSNorm+RoPE 冇 validated 的 bf16 中間 rounding（validated: `bf16(buf*rstd*nw)`、`bf16(cos/sin)`、`bf16(p0)` then add）；ConvRot radix-2 butterfly vs validated radix-4（數學等價、f32 次序差）；MLP kernel 由 int8 act 直接 f32 重算 gate/up（validated fc1 GEMM 輸出係 bf16-rounded）。→ 預期 relL2 唔會係 0，可能 ~1e-3–1e-2；**未量**。

### 2.4 p10 fused patch：bot 版 vs 我重寫版

- bot `p10-dit-fused-integration.patch`（`69b649bc…`）對 p54 `p10_long_dit.cpp`（`c2847ae8…`）`patch --dry-run -p0` → **7 hunks 全部成功（offset 3–49，無 fuzz）**；實套後 icpx → **20+ errors**（fatal: too many errors）。
- 錯誤：`redefinition of 'variant'`、`expected unqualified-id`（line 449 重複 signature：bot patch 的 hunk 2 把 original 的 `int variant, …` 續行無刪，又加一行長 signature）；`use of undeclared identifier 'S'/'t0'/'R'/'shift_msa'/'scale_msa'/'impl'/'dump_qkv'/'fn'/'attn_scale'`（KV pass 的 `for (int64_t r0 = 0; r0 < S; r0 += R) {` 被刪走）；MLP pass 同樣冇 `for`；fail-closed 分支入面有 `tm->mlp_ms += now_ms() - t2; return true;`（stray）；`p10_open` 加 `g_p10.push_back(c)` 後又保留原本 `g_p10.push_back(c)`（重複）→ retry 會 double handle。
- **我重寫**（`p56_corrected_p10_fused_integration.patch`，對 p54 orig，`patch -p1` clean、輸出 md5 `4599b268…`）：6 hunks。
  - 新 block（after `#include <vector>`）：`#include "xpu_dit_perf_opt/dit_perf_opt.hpp"`、`struct P10PerfOptConfig {use_fused_kv/mlp/final=false, weight_resident=false, chunk_rows=8192, fail_closed=true}`、`p10_perf_opt_cfg()`（env: `P10_USE_FUSED_KV/MLP/FINAL`, `P10_WEIGHT_RESIDENT`, `P10_CHUNK_ROWS`, `P10_PERF_OPT_FAIL_CLOSED`）、`to_perf_opt_cfg()`、`block_weights_view(bw)`（zero-cost view：wqkv/wo/wfc1/wfc2 + n1/n2/qn/kn）、`p10_weight_resident_stage()`（~18 GiB vs 28 GiB budget check，唔 copy）。
  - `p10_block` 改 `static bool` + `const P10PerfOptConfig* pcfg = nullptr`；KV pass：`cfg.use_fused_kv` 時 call `launch_fused_kv_projection(q, w.x + r0*HIDDEN, dlw, shift_msa, scale_msa, w.mod_row, w.cosf + r0*48, w.sinf + r0*48, w.qf, w.kf, w.vf, rows, S, w.Sp, r0, vscale, dcfg, &kvr)`；fail → `if (cfg.fail_closed) { tm->attn_kv_ms += now_ms()-t0; return false; }` else validated sequence；`else` = validated sequence 原樣。MLP pass 同構（`w.delta + r0*HIDDEN`、`w.mod_row`），**兩條路都** 照原本 call `gated_residual_p5`（後續 validated residual）。`stop_stage` return `true`。
  - `p10_open`：`p10_weight_resident_stage(*c->p6, &c->last_err)` 失敗 → close p6、return -1；單次 `g_p10.push_back(c)`。
  - `p10_forward`：`P10PerfOptConfig pcfg = p10_perf_opt_cfg();`、`if (!p10::p10_block(..., &pcfg)) { c.last_err = "p10_block failed (perf-opt fail-closed)"; return -1; }`。
- 關鍵：bot patch 把 `w.mod_row + r0` 同 `row_offset = r0` 一齊傳（double offset；wrapper/ref 係 `mod_row[row_offset + r]`）→ 我傳全域 `w.mod_row`。
- `p10_long_dit.cpp` 改後 build rc=0（與 `p11_attn_flash.cpp`、`dit_perf_opt.cpp` 一齊；`src/` 係 `site/src` 的 copy，`-I include -I include/xpu_dit_perf_opt`）。

### 2.5 md5 摘要

| 檔 | md5 | 備註 |
|---|---|---|
| `site/phase10/p10_long_dit.cpp.orig` / p54 `p10_long_dit.cpp` | `c2847ae8303851bd4fa48a752336cc5f` | p54 validated |
| `site/phase10/p10_long_dit.cpp`（p56 corrected） | `4599b268be37804a0a5864d00d5afd25` | 未 build 前已確認 same |
| `src/dit_perf_opt.cpp` (= perf_opt_ref fixed) | `601616a1dbe2533b621c5cd59898506c` | 含 qkv_out fix + wiring + mr<0 fix |
| `include/xpu_dit_perf_opt/dit_perf_opt.hpp` | `3212ccb28f28671ac3e235ef2b6df0a0` | 加 q_out param |
| bot-2 origs | hpp `b3344852…`、cpp `536bcc93…`、test `c54e2e5a…`、patch `69b649bc…` | 未改 |
| `build/libp10dit.so`（最終） | `1f3ee34e2c4f7e653a1572f47e82e814` | 含 wiring+mrfix |
| `build/libp10dit.so`（pre-wiring；default-off cell 用） | `f143c811957e36dbedacf5f8f03b0855` | 只差 wiring；off path 相同 |
| p54 `build/libp10dit.so` | `9f7524fe5de0b80aee95b934390b3b3a` | anchor |

---

## 3. gated default-off bit-identical（已完成）

cell：`p56_run_cell.sh step1_defaultoff 700 1 res_multistep`（`work/` = p54 work 拷貝；`xpu/phase11/p11_run.py --stage dit --te-dir /tmp/xuan-xpu-p56/te_124f --frames 124 --width 1344 --height 768 --steps 1 --sampler res_multistep --seed 4242 --nlayers 50 --chunk 8192 --dit-lib /tmp/xuan-xpu-p56/build/libp10dit.so`；`P10_VSCALE=0.000244140625`；`P10_USE_FUSED_*` unset；單 process、timeout --signal=KILL、snapshots before/after、2 s xpu-smi monitor + 3 s host-mem monitor）。

| 項目 | p56 default-off | Phase 54 `step1_old` baseline |
|---|---|---|
| rc | 0 | 0 |
| DiT wall | 37.27 s（load 9.00 / refiner 0.73 / sampler 26.53） | 36.33 s（load 8.92 / refiner 0.72 / sampler 26.62） |
| forward ms | 26,113.4 | 26,221.2 |
| attn / kv / mlp ms | 16,743.7 / 3,615.3 / 3,435.3 | 16,813.5 / 3,625.9 / 3,453.2 |
| embed / upload / final ms | 178.5 / 106.2 / 81.5 | 178.9 / 89.2 / 81.7 |
| p10_mem_mib [weights, ws, total] | [18,470.8, 2,808.2, 21,279.1] | 同 |
| **latents vs baseline** | **video relL2 0.0 bit_identical true；audio relL2 0.0 bit_identical true** | — |
| final_latents.pt md5 | `61339235e15960e326bb6a9b008324d6` | 同（byte-identical） |
| VRAM peak（sampler） | **23,895 MiB** | 24,316 MiB（Phase 54 old_res8 係 8-step；step1 對照用同一 cell） |
| host MemAvailable min | 28,377 MiB | 28,109 MiB（p54 old_res8） |
| gate | resets 1→1、oops 0、oom 2、zombies 0、healthy 3 | — |

→ **default-off path bit-identical**；`P11_ATTN_BACKEND` 仍 default old。

---

## 4. fused reachability（設計/靜態；fused 實測未完成）

- **WI cap（wrapper）**：KV wrapper：`wi = R * ceil(inner/8) = R*896` → R=8192 → 7,340,032 > 98,304 → **fail-closed**（`"kv: R*ceil(inner/8)=… exceeds 98,304 WI cap; reduce chunk_rows"`）；MLP：`R*ceil(ffn/8) = R*1792` → R=8192 → 14,680,064 → fail-closed。→ **可達需 chunk_rows ≤ 109（KV）/ ≤ 54（MLP）**（同任務/前階段描述一致）。
- **device kernel WI**：prologue WI = R（nd_range R×1, SLM 22.5 KB）；qkv gemm **WI = R*21504** → R ≤ 4 per launch（已 tile gemm_tile=4）；rope gather WI = R*56 → R ≤ 1755（已 tile rope_tile=1755）；mlp swiglu WI = R（1 WG/row, SLM 72.7 KB）但每個 work-item 順序做 ffn×hidden×2（gate/up）+ convrot + quant + hidden×ffn down → 單 item 極慢（14,336×5,376×2 + … ≈ 2.3e8 MAC/row）；validated path 係 oneDNN/ESIMD → 即使 R=54/109 亦會極慢（可能分鐘級/step 或更長）。→ 未在 p10 runner 試（時間/安全）。
- **p10 runner 上的 fused 未試**：(a) chunk 8192 + P10_USE_FUSED_KV=1 → 會即 fail-closed（wrapper cap），「安全」但要試；未試（因 incident 停手）；(b) chunk 109 / 54 → 未試。
- **小 harness**（`work/xpu_p56_fused_small_test.cpp`；R=4, Sp=64, 真 dims, synthetic, icpx -fsycl）：**segfault → engine reset**（見 §5）——**未取得任何 parity/timing 數字**。

---

## 5. 事故（fused small harness）

- 時間：2026-12-25 06:59:24–25 CST（2026-12-24 22:59:24Z），`work/xpu_p56_fused_small_test`。
- 症狀：2.4 s 後 **SIGSEGV** `xpu_p56_fused_s[81762]: segfault at ffffeaab54dfd600 ip 0000000000409fdf sp … error 5 in xpu_p56_fused_small_test[9fdf,403000+25000] likely on CPU 8`；1 s 後 `xe 0000:03:00.0: [drm] Tile0: GT0: Faulted Address: 0x0000c001ffd40000; FaultLevel: 4; EngineClass: 3 bcs; Fault response: Unsuccessful -ENOENT; Engine reset: engine_class=bcs, guc_id=3`。
- 根因（靜態，addr2line 0x409f9f–0x409fdf = `xpu_dit_perf_opt::ref_kv_projection`）：harness line 125 `ref_kv_projection(h_x.data(), dlw, …)` 用**同一個 `dlw`**（`wqkv = {d_wqkv, d_sqkv, …}` 全部係 `sycl::malloc_device`）→ host ref 讀 `w.wqkv.weight[k]` = device USM 位址 → CPU segfault。host 死後 device 上 in-flight 工作（ASID 670552）→ xe bcs engine reset。
- 判斷：**唔係 fused device kernel 本身 fault**：segfault IP 在 host `ref_kv_projection`；fused KV wrapper 內部已 `q.wait()` 返回（segfault 係之後嘅 ref call）；faulted 地址同 baseline 的 host-segfault reset（Dec 24 16:18:56，p47_standalone_ segfault at device-USM pointer → 同 0x0000c001ffd40000）一樣 pattern。**但** `q.wait()` 只代表 enqueue/wait 完成；fused KV kernel 輸出是否正確**未知**（stdout buffered，無輸出）。
- 後果：**resets 1 → 2**（baseline 由 1 變 2；記錄）；oops 0→0；oom 2→2；zombies 0→0；healthy 3；uptime 連續（no reboot）；GPU 之後 idle 228 MiB（短暫 415 MiB transient 後回落）；`xpu-smi ps` no data；無 residual process。
- 修正（**未跑**）：harness 應另建 host `DitLayerWeights h_dlw`（host vectors）俾 `ref_kv_projection`，device `dlw` 只俾 device wrapper（`samples/p56_dit_perf/xpu_p56_fused_small_test.cpp` 係 v1 原樣）。**coordinator 決議 (a)：停止所有 GPU work；本階段不再重試（including corrected harness）**。→ Phase 57 再決定 corrected harness 或 standalone fused-vs-validated harness。
- **規則**：立即停手；之後未再開任何 GPU job；未 reboot/poweroff；未連續盲試。

---

## 6. B70 收尾狀態

- 快照 `samples/p56_dit_perf/out/final_snapshot.txt` & `INCIDENT_2026-12-25_fused_small_test.md`；`samples/p56_dit_perf/runs/step1_defaultoff/gate.log`。
- 現狀（2026-12-25 07:04 CST / 23:04Z）：uptime 連續 **2d 14:24**（up since 2026-12-22 16:40，無 reboot）；GPU **idle 228 MiB、util 0%**；`xpu-smi ps` no data；無 residual GPU/probe process（只剩 system `xpu-fan-keepawake.sh` sleep、owner 容器、sshd）；**resets 2**（baseline 1 + 本階段 incident 1）；**Oops 0**；**OOM-kill 2**；**zombies 0**；**owner containers healthy 3**（open-webui、artex-postgres-1、artex-docker-socket-proxy-1；另 artex-gateway/artex/juice-shop Up）；host MemAvailable ~30 GiB；無 SSH hang。
- **`/tmp/xuan-xpu-p56` 保留**（含 build/、logs/、runs/step1_defaultoff/、work/、patches/、perf_opt_ref/、site/、src/、te_124f/）。`/tmp/xuan-xpu-p54`、`/tmp/xuan-xpu-p52`、`/tmp/xuan-xpu-p55` 未改。**未 commit**。

---

## 7. 剩餘（Phase 57 建議）

1. **fused-vs-dense relL2 gate 未量測**：corrected harness（host `DitLayerWeights` for ref；device dlw 只給 wrapper；或 standalone fused-vs-validated：直接 call validated `launch_fused_rmsnorm_mod_convrot_quant_i8` + `xpu_i8_gemm_bf16` + `launch_qk_rmsnorm_rope_chunked` + `gather_qkv_f16_rows` 做 oracle）。注意：device kernels 係 f32/reference-like，唔係 validated exact（§2.3 語義差列）；若 relL2 > 3e-3，需要把 kernel 3/4 改成 validated rounding/radix-4 或提升 gate 標準（owner 決定）。
2. **fused 內部 tiling 令 chunk 8192 可達**：KV wrapper cap R*ceil(inner/8)；qkv gemm WI=R*21504；MLP WI=R；性能（scalar kernels 極慢）→ 要 XMX/oneDNN GEMM、per-row 平行化，否則 fused 只係 correctness prototype。
3. `ref_kv_projection` / `ref_mlp_swiglu` 的 `mr<0`「quantized zeros」vs validated kernel「skip AdaLN」語義差（kernel 1 已跟 validated）。
4. **attention 重設計**（Phase 54 fail band：new 9.1 vs old 135.4 TFLOP/s）或回 old 路線；owner 的 parity oracle 決定。
5. p50c/d/e 驗證、B18/B19 owner 項、`phase51-integration.patch` 對真 tree、全模組 GPU parity。
6. **B70 reset baseline 由 1 變 2**：之後階段的 gate 用 resets=2 做 baseline（或 owner 決定是否要重設 gate 定義）。

---

## 8. 交付物 / 重現

- `XPU_PORT_PHASE56.md`（本檔）
- `xpu/phase56/patches/`：
  - `p56_fixes_dit_perf_opt.hpp.patch`（header：`__hip_half* q_out`）
  - `p56_fixes_xpu-dit-perf-opt.patch`（cpp：qkv_out→q_out、final_gather_linear 參數、B13 wiring、kernel1 mr<0）
  - `p56_fixes_test_dit_perf_opt.patch`（test compile fixes）
  - `p56_corrected_p10_fused_integration.patch`（對 p54 `p10_long_dit.cpp` 的 corrected fused integration）
- `samples/p56_dit_perf/`：`logs/`（icpx r0/r1、build_p56.log、perfopt_host_test*.log、icpx_fused_small_test_build*.log、fused_small_test_run.log）；`out/{results_summary.json,INCIDENT_2026-12-25_fused_small_test.md,final_snapshot.txt}`；`runs/step1_defaultoff/{run.json,gate.log,env_snapshot.txt,rc.txt,latents_vs_p54_step1.txt}`；`xpu_p56_fused_small_test.cpp`。
- B70 `/tmp/xuan-xpu-p56` 保留。

**參考命令（重現）**
```bash
# p56 tree 準備（已做）
ssh b70 'ls /tmp/xuan-xpu-p56; md5sum /tmp/xuan-xpu-p56/site/phase10/p10_long_dit.cpp /tmp/xuan-xpu-p56/build/libp10dit.so'
# icpx：perf-opt TU（fixed）
ssh b70 'set +u; source /opt/intel/oneapi/setvars.sh; cd /tmp/xuan-xpu-p56/perf_opt_ref/xpu-dit-perf-opt && icpx -fsycl -std=c++20 -fsyntax-only -I include src/dit_perf_opt.cpp'
# build libp10dit.so（fixed + wired）
ssh b70 'cd /tmp/xuan-xpu-p56 && bash build_p56.sh /tmp/xuan-xpu-p56'
# host tests
ssh b70 'set +u; source /opt/intel/oneapi/setvars.sh; cd /tmp/xuan-xpu-p56/perf_opt_ref/xpu-dit-perf-opt && g++ -std=c++20 -O2 -I include -I /opt/intel/oneapi/compiler/2026.2/include -I /opt/intel/oneapi/compiler/2026.2/include/sycl tests/test_dit_perf_opt.cpp src/dit_perf_opt.cpp -o /tmp/xuan-xpu-p56/work/dit_perf_opt_test -L /opt/intel/oneapi/compiler/2026.2/lib -lsycl && /tmp/xuan-xpu-p56/work/dit_perf_opt_test'
# gated default-off cell（已做）
ssh b70 'cd /tmp/xuan-xpu-p56 && bash p56_run_cell.sh step1_defaultoff 700 1 res_multistep'
# latents 對比
ssh b70 '/home/imbelliz/h3-intel/.venv-xpu/bin/python /tmp/xuan-xpu-p54/p54_latent_cmp.py /tmp/xuan-xpu-p56/runs/step1_defaultoff/out/final_latents.pt /tmp/xuan-xpu-p54/runs/step1_old/final_latents.pt'
```
