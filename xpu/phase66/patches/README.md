# Phase 66 patches — XMX/oneDNN fused KV/MLP merge + compile/link fixes (B70 icpx 2026.2.1, oneDNN 2026.1.1)

Phase 66 係「B70 compile/link XMX（`xpu_i8_gemm_bf16`）+ 一次 gated native R=64 run」。
已 compile/link 成功、跑了**一次**正式 scripted gated run（新 tag `minharness_mlp_R64_p66`）：
**rc=1、GATE FAIL（gate failures=2）** — **KV v relL2 1.3729、MLP delta relL2 8.5088e-3**；
效能達標方向：fused_kv 263.2 ms（p65 343.9 ms）、fused_mlp 480.0 ms（p65 5766.4 ms，12×）。
resets 0→0、Oops/OOM/zombies 0→0、healthy 3、無事故、無 retry、無第二 run。詳見 `XPU_PORT_PHASE66.md`。

## 檔案

| patch | 內容 |
|---|---|
| `p66_bot2_delivered_vs_adapted_cpp.patch` | bot-2 交付原始 `xpu-dit-perf-opt/src/dit_perf_opt.cpp`（md5 eb6a48de…）→ p66 adapted（a12a5a8d…）：compile 修復（kernel 3 還原 p65 validated 含 q_out、`auto wg`、`group_barrier`、`p66_sg_reduce_i64`、`wg_sum_reduce` raw pointer、final-* wrapper 的 `q` 參數、`get_multi_ptr`、scalar fallback helper 位置）、還原 p65 MLP layout guard 及順序（SLM cap 先於 layout guard）、新增 XMX 指標欄位（xmx_calls/xmx_rc/rope_launches/gemm_impl/epilogue_launches）與 opt-in `P66_PROFILE` stage profile、新增 `launch_fused_gemm_scalar_tiled` fallback、補 `<chrono>/<cstdio>/<cstdlib>`。**未改 XMX 演算法、未改 ref 的 V 索引（仍為 bot-2 的 `vrow[d]`，見 §5.1 根因）**。 |
| `p66_bot2_delivered_vs_adapted_hpp.patch` | bot-2 header（9ab9ae07…）→ p66 adapted（66a1d376…）：`extern "C"` 宣告移入 `namespace xpu_dit_perf_opt`（C linkage 符號名不變、同簽名）、補回 `launch_qk_rmsnorm_rope_gather_tile` 的 `q_out`、新增結果欄位 + `launch_fused_gemm_scalar_tiled` 通過 `detail_kernels` 宣告（註：最終實作在匿名 namespace，header 宣告僅供參考/不影響編譯，可留）。 |
| `p66_dit_perf_opt_xmx.patch` | p65 validated `samples/p65_minharness/tree/dit_perf_opt.cpp`（e7099f87…）→ p66 `samples/p66_minharness/tree/dit_perf_opt.cpp`（a12a5a8d…）：XMX 重設計 merge + 適配全 diff。 |
| `p66_dit_perf_opt_hpp_xmx.patch` | p65 hpp 742bd96e… → p66 hpp 66a1d376…。 |
| `p66_harness_xmx.patch` | p65 harness a2b90fbc… → p66 harness 9c81b758…：`xmx_gemm`/`--scalar-gemm`/`P66_PROFILE`/`P66_SCALAR_GEMM`、`fused_kv xmx=…`/`fused_mlp xmx=…` 報告行與 profile 行。 |
| `p66_run_minharness_script.patch` | `samples/p65_minharness/p65_run_minharness.sh`（81c7bfbf…）→ `samples/p66_minharness/p66_run_minharness.sh`（29c8e771…）：目錄 `/tmp/xuan-xpu-p66`、binary `xpu_p66_minharness_native`、tag 預設 `minharness_mlp_R64_p66`、env_snapshot 加 `P66_PROFILE`/`P66_SCALAR_GEMM`、leftover p66 process 檢查、標籤 p66。timeout/INT+45 s grace、monitor、baseline/after gate 不變。 |
| `p66_preflight_script.patch` | p65 preflight（c0e6a842…）→ p66 preflight（6518c353…）：目錄/binary 名改 p66，其餘（`--no-gpu --mlp --R/S/Sp --row-offset [--rehearse] [--dump-rows]`、timeout 60 s INT+30）不變。 |
| `xpu/phase66/bot2_xmx_delta/` | p66 adapted tree 來源（inc/hpp、src/cpp、harness）與 `xpu_i8_gemm.cpp.orig`（xpu/src/xpu_i8_gemm.cpp 原檔 copy，md5 6bbea47f…，未改）。 |

## 已驗證（B70）

- `p66_build_minharness.sh`（icpx 2026.2.1 + dnnl 2026.1.1）：preflight rc=0、native rc=0、**0 errors / 0 warnings**（log md5 d41d8cd9… = 空）；native 9b0f7627…、preflight 8b1c632e…；native `__asan`=0、DeviceSanitizer=0；preflight `__asan`=688；`nm -C` → `T xpu_i8_gemm_bf16`。
- ASan `--no-gpu --mlp --R 1 --S 128 --Sp 128` → rc=0、1.54 s、gate failures=0。
- ASan `--no-gpu --mlp --R 64 --S 128 --Sp 128 --rehearse --dump-rows` → rc=0、30.996 s、kv tile=5/mlp tile=1、bounds ok=1、gate failures=0。
- ASan `--no-gpu --reject-test` → 7/7 PASS。
- 單次 gated native run `minharness_mlp_R64_p66`（300 s INT+45 grace）→ **rc=1、wall 1.386 s、GATE: FAIL**；fused_kv 263.2 ms、fused_mlp 480.0 ms、xmx_rc=0、gemm_impl='jit:gemm:any'；KV q/k PASS（2.908e-3/2.862e-3）、**KV v FAIL 1.3729**、**MLP delta FAIL 8.5088e-3**；resets 0→0/Oops 0/OOM 0/zombies 0/healthy 3。**無 retry、無第二 run。**

## 根因（見 XPU_PORT_PHASE66.md §5）

- **KV v FAIL**：bot-2 交付的 `ref_kv_projection` 把 V 索引改成 `vrow[d]`（其「FIX C1」），而 validated p65 的 ref 是 `vrow[h*D+d]`（device 端以 head-offset `qrow` 的 `vrow[d]` 等價）。device V 正確、ref 錯誤 → gate 假 FAIL（cos 0.0074 = Phase 59 曾見的錯誤特徵）。**修**：ref 改回 `vrow[h*D+d]`（1 行）。
- **MLP delta FAIL**：XMX fc1 = oneDNN int8 GEMM **bf16 輸出**；ref 是 **f32** int64 acc。bf16 舍入（~1.6e-3 fc1 out → SwiGLU -> ConvRot+quant -> fc2）實測 delta relL2 8.51e-3 > 3e-3 gate；cos 0.99996 → 精度級而非邏輯級。**修（Phase 67）**：fc1 改用 f32 輸出（`xpu_i8_gemm_f32` extern "C" 宣告，xpu_i8_gemm.cpp 已有定義；epilogue 讀 float），fc2 維持 bf16。

## 注意

- `use_xmx_gemm` default true；fused toggles default off；validated dense path 未改（p10/p5 未改動）。
- 所有 kernel launch ≤ 98,304 WI；SLM per launch ≤ 131,072 B（KV prologue 5×23,552=117,760；MLP epilogue 1×115,712）。
- 未 commit；p65/p64/p63/p62 樹未改；bot-2/NIMNIM 原檔唯讀未改。
