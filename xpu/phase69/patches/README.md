# Phase 69 patches — runtime SLM cap query + conservative per-kernel SLM budget（p68b → p69 tree；P68_OPT_TILE=1 single gated R=64 run）

Phase 69 = 由 p68b tree 派生 `/tmp/xuan-xpu-p69`；本階段只加 **安全量測**（runtime `local_mem_size` 查詢 + `P69_KV_SLM_CAP` / `P69_MLP_SLM_CAP` 保守 SLM budget + tile plan print 的 `slm_cap_hw/slm_cap_used/slm_total` 欄位），**冇改 arithmetic / gate / ref / toggles / kernel**；p68b 的 compact kernels（`P68_OPT_TILE=1`）是主體，本次第一次上 B70 GPU 驗證。
詳細數據/分析：`XPU_PORT_PHASE69.md`。samples：`samples/p69_minharness/{tree,scripts,logs,runs,probe}`。

| patch | 內容（vs p68b tree；`patch -p1`，已在 B70 dry-run + 套用驗證） |
|---|---|
| `p69_dit_perf_opt_slm_cap.patch` | `src/dit_perf_opt.cpp`（0de87048… → **8d561804c48ef49483df13011f21831a**）：(1) `p69_env_slm_cap()` / `p69_slm_budget()`（env `P69_KV_SLM_CAP` / `P69_MLP_SLM_CAP`，bytes；unset/0 = p68 行為）；(2) `p69_device_slm_cap(q)`：`q.get_device().get_info<sycl::info::device::local_mem_size>()`（B70 = 131,072 B；`&q == nullptr` 的 no-gpu reject-test 路徑回 `kMaxSlmBytes`；try/catch fallback）；(3) KV wrapper：`slm_cap_hw = min(kMaxSlmBytes, local_mem_size)`, `slm_cap = p69_slm_budget(slm_cap_hw, "P69_KV_SLM_CAP")` → `row_tile_for(..., slm_cap)`；(4) MLP wrapper 同（`P69_MLP_SLM_CAP`）；(5) tile plan print 加 `slm_cap_hw= slm_cap_used= slm_total=`。**p68b kernel / arithmetic / gate 不變**；`xpu_i8_gemm.cpp` 6bbea47f…、harness ee648d32…、hpp 98eceb0e… 未改。 |
| `p69_build_minharness_script.patch` | `p68b_build_minharness.sh` → `p69_build_minharness.sh`：目錄/binary 改 p69（`xpu_p69_minharness_{native,preflight}`）；flags 完全不變（icpx 2026.2.1 + dnnl 2026.1.1）。 |
| `p69_preflight_script.patch` | `p68b_preflight.sh` → `p69_preflight.sh`：目錄/binary 改 p69。 |
| `p69_run_minharness_script.patch` | `p68b_run_minharness.sh` → `p69_run_minharness.sh`：目錄/binary 改 p69；tag 預設 `minharness_mlp_R64_p69_opt`；**`P68_OPT_TILE` 預設 1**（p69 正式 run 開 compact kernels）；新增 `export P69_KV_SLM_CAP=${P69_KV_SLM_CAP:-65536}` / `export P69_MLP_SLM_CAP=${P69_MLP_SLM_CAP:-131072}`；env_snapshot 加兩個欄位、`ph69:` 行；timeout INT300+45 grace、monitor 0.5 s、baseline/after gate 不變。 |

**驗證**：`patch -p1 --dry-run` 對 p68b `src/dit_perf_opt.cpp` PASS，套用後 md5 = p69 tree md5（8d561804…）；scripts 為 p68b→p69 全 diff。

**唯一一次 GPU run `minharness_mlp_R64_p69_opt`（08:40:14Z–08:40:18Z）**：rc=0、wall 1.248865791 s、`GATE: PASS`、`SUMMARY: gate failures=0`；KV q/k/v relL2 **2.908220e-03 / 2.862497e-03 / 1.724066e-03**、MLP delta **1.149935e-04**（逐位同 p67/p68）；KV 238.0 ms（prologue 101.919 / gemm 20.088 / rope 115.752；xmx_calls=2、rope_launches=2、launches=6、rt=32 tiles=2）；MLP 386.6 ms（prologue 70.055 / gemm 46.559 / epilogue 269.430；xmx_calls=64、epilogue_launches=32、launches=128、rt=2 tiles=32）；resets 0→0、Oops/OOM/zombies 0→0、healthy 3→3；VRAM peak 859 MiB；host avail min 28,653 MiB；power peak 96 W；temp 44 °C。**無 retry、無第二 run。**
