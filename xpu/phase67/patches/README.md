# Phase 67 patches — 修 Phase 66 兩個 parity items（ref V index、fc1 f32 output）+ 單次 gated native R=64 run（PASS）

Phase 67 係「先修 parity、再單次 gated run」。`/tmp/xuan-xpu-p67` = `cp -a /tmp/xuan-xpu-p66`（p66/p65/p64 tree 未改）；只改三處：
(a) host reference `ref_kv_projection` 的 V index 還原 p65 validated `vrow[h*D+d]`（device V 不變）；
(b) MLP fc1 GEMM 改 **f32 output**（`xpu_i8_gemm_f32`，dst f32；不再有中間 bf16 cast）→ epilogue 讀 f32（`launch_fused_mlp_epilogue_tile_f32in`），fc2 維持 `xpu_i8_gemm_bf16`；default on，canary `P67_F32_FC1_OUT=0` / `--bf16-fc1` 回 p66 bf16-fc1 路徑；
(c) 指標欄位改名 `f32_fc1_output`（config default true）+ workspace 計算 fc1 f32（2× bf16）+ harness 報告行。
**單次 gated native R=64 run `minharness_mlp_R64_p67`：rc=0、wall 1.316 s、GATE PASS、gate failures=0、KV v relL2 1.724066e-03、MLP delta 1.149935e-04、KV q/k 2.908220e-03/2.862497e-03（同 p65/p66）、resets 0→0、Oops/OOM/zombies 0→0、healthy 3、無事故、無 retry、無第二 run。** 詳見 `XPU_PORT_PHASE67.md`。

## patch 清單

| patch | 內容（vs p66 tree；`patch -p1` 套用，已 dry-run PASS） |
|---|---|
| `p67_dit_perf_opt_fix.patch` | `samples/p66_minharness/tree/dit_perf_opt.cpp`（a12a5a8d…）→ p67（c565fe4d…）：(1) `ref_kv_projection` V 行 `vrow[d]` → `vrow[h * D + d]`（p65 validated ref；device kernel 3 仍 `vrow[d]`，未動）；(2) MLP wrapper：`fc1_f32 = cfg.use_xmx_gemm && cfg.f32_fc1_output`，新 `d_fc1_f32` f32 緩衝（`[R,2*ffn]` f32；`mlp_workspace_bytes` 同步 2×），fc1 GEMM 呼叫 `xpu_i8_gemm_f32(..., d_fc1_f32, rows, hidden, fc1_combined, &q, &impl)`（rc!=0 fail-closed `mlp: xpu_i8_gemm_f32 fc1 failed rc=`）；epilogue 走 `launch_fused_mlp_epilogue_tile_f32in`；fc2 仍 `xpu_i8_gemm_bf16`；所有 free 路徑 `if (d_fc1) / if (d_fc1_f32)` 條件化；(3) epilogue body 改 `template <typename TIn> launch_fused_mlp_epilogue_tile_impl`，`launch_fused_mlp_epilogue_tile`（bf16）與 `launch_fused_mlp_epilogue_tile_f32in`（float）兩個 entry point（`__hip_bfloat16` 版行為不變）。**fc2、KV、scalar fallback、toggles default、validated dense path 未改。** |
| `p67_dit_perf_opt_hpp_fix.patch` | `dit_perf_opt.hpp`（66a1d376…）→ p67（dbf5f2f4…）：加 `extern "C" int xpu_i8_gemm_f32(...)` 宣告（同 xpu_i8_gemm.cpp 定義，namespace `xpu_dit_perf_opt` 內 C linkage，符號名 `xpu_i8_gemm_f32`）；`DitPerfOptConfig::f32_fc1_output = true` 新 toggle；`detail_kernels::launch_fused_mlp_epilogue_tile_f32in` 宣告。**p10 API 簽名不變。** |
| `p67_harness_fix.patch` | `xpu_p57_fused_small_test.cpp`（9c81b758…）→ p67（2f914751…）：`CaseCfg.f32_fc1=true`、`cfg.f32_fc1_output=cc.f32_fc1`、`--bf16-fc1` flag、`P67_F32_FC1_OUT=0` env（回 p66 bf16 fc1）；其餘 argv/閘值/報表行不變。 |
| `p67_build_minharness_script.patch` | `p66_build_minharness.sh` → `p67_build_minharness.sh`：目錄/binary 改 p67；尾部加 `nm -C \| grep xpu_i8_gemm_f32`、`nm \| grep -c xpu_i8_gemm_f32`、`ldd \| grep -ci dnnl` 檢查。compile flags 完全不變（icpx 2026.2.1 + `-I dnnl/2026.1/include -L .../lib -ldnnl -Wl,-rpath,...`）。 |
| `p67_preflight_script.patch` | `p66_preflight.sh` → `p67_preflight.sh`：目錄/binary 改 p67；其餘不變（`--no-gpu --mlp --R/S/Sp --row-offset [--rehearse] [--dump-rows]`，timeout 60 s INT+30）。 |
| `p67_run_minharness_script.patch` | `p66_run_minharness.sh` → `p67_run_minharness.sh`：目錄/binary 改 p67；tag 預設 `minharness_mlp_R64_p67`；env_snapshot 加 `P67_F32_FC1_OUT` 與一行 ph67 說明；`leftover p67 procs`；timeout INT 300 s + 45 s grace、monitor 0.5 s xpu-smi+host mem、baseline/after gate（resets/Oops/OOM/zombies/healthy/free）不變。 |

> `xpu_i8_gemm.cpp` **未改**（md5 6bbea47f…，同 worktree `xpu/src/xpu_i8_gemm.cpp`；`xpu_i8_gemm_f32` 定義本來已在裡面，`dst_dt=0`/DT::f32 dst、`attr.set_scales` + `fpmath_mode::any` 同 bf16 版，只係 dst dtype + bandwidth 2×；無 CMake 改動，CMake 只在 build/CMakeLists 外，tree 用 icpx 命令建置）。

## 已驗證（B70；md5 與 logs 在 `samples/p67_minharness/`）

- build：preflight rc=0、native rc=0、**0 errors / 0 warnings**（build log 空檔 d41d8cd9…）；native **b62221b6…**、preflight **edc76484…**；native `__asan`=0、DeviceSanitizer=0；preflight `__asan`=688；`nm -C` → `T xpu_i8_gemm_bf16`、**`T xpu_i8_gemm_f32`**；`ldd | grep -ci dnnl`=1。
- ASan `--no-gpu --mlp --R 1 --S 128 --Sp 128` → rc=0、wall 1.511 s、gate failures=0（log 53a5c47f…）。
- ASan `--no-gpu --mlp --R 64 --S 128 --Sp 128 --rehearse --dump-rows` → rc=0、wall 30.408 s、kv tile=5 / mlp tile=1（rehearse plan 72,704 B SLM/row；wrapper 仍以 115,712 B/row 計 → tile=1）、bounds ok=1、gate failures=0（log 6128837f…）。
- ASan `--no-gpu --reject-test --R 1 --S 8` → 7/7 PASS、failures=0（log 620a0a93…）。
- 單次 gated native run `minharness_mlp_R64_p67`（300 s INT+45 grace）→ **rc=0、wall 1.316340797 s、GATE PASS**；KV q/k/v **PASS**（2.908220e-03 / 2.862497e-03 / **1.724066e-03**）、MLP delta **PASS 1.149935e-04**；fused_kv 232.942 ms（xmx_calls=13 rc=0 rope=13）、fused_mlp 482.482 ms（xmx_calls=128 rc=0 epilogue=64）、`gemm_impl='jit:gemm:any'`；resets 0→0、Oops 0→0、OOM 0→0、zombies 0→0、healthy 3；VRAM peak 859 MiB；host avail min 28,626 MiB；power peak 97 W；temp peak 45 °C。**無 retry、無第二 run。**
