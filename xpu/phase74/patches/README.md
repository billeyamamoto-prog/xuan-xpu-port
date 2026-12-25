# Phase 74 patches — p10 tree rebuild + adapted NIMNIM attention micro-opt (P11_ATTN_MICRO) on B70

Phase 74 = **重建 `/tmp/xuan-xpu-p74` p10 tree（由 worktree xpu/phase10 + xpu/src + xpu/phase6 + xpu/phase11 重建；base md5 8d38ce55…/078f473a…/04e77a09… 對 NIMNIM patch header 三個全對）** + **套用/適配 NIMNIM `p11_attn_micro_p10.patch`**（其 base c2847ae8… 係 Phase-54 tree，含 flash backend；worktree phase10 係 8d38ce55… 冇 flash → 手動去掉 4 段 flash context）→ **compile rc=0**（libp10dit.so md5 150c75a4…）+ **gated 1-step A/B**（old micro=0 26,092 ms；micro=1 25,216 ms −3.36%；micro=2 25,997 ms −0.36%；micro=3 25,066 ms −3.93%；4 個 run 的 latents 全部 bit-identical、relL2 0.0、max_abs 0.0、finite；VRAM peak ≤25,812 MiB；4×GATE PASS、0 事故）。

## (A) 適配（vs NIMNIM patch 的 4 段 flash context；詳見 `p74_micro_vs_full.diff`）

| # | micro_full 有（base c2847ae8 含 flash） | adapted（base 8d38ce55 冇 flash） |
|---|---|---|
| 1 | `#include "p11_attn_flash.hpp"` + 註解 | 刪除（保留 `#include "p11_attn_micro.hpp"`） |
| 2 | `attn_dispatch()` 整個 function（`p11attn::backend_from_env()` + flash_attention + fallback） | 刪除 |
| 3 | `p11_attn_backend_name()` / `p11_attn_error()` 兩個 extern "C" observability | 刪除 |
| 4 | bench 的 `bench_scale` 和 `attn_dispatch(q,w,rows,fn,bench_scale)`、Q-pass 的 `attn_dispatch(q,w,rows,fn,attn_scale)` | 還原原 `fn(w.qf, w.kf, w.vf, w.alpha, w.of, (int)rows, (int)S, HEADS, HEADS, (void*)&q)`（Q-pass）及 `(int)w.S`（bench） |

**micro 邏輯（NIMNIM patch 逐字）**：`P11_ATTN_MICRO` bit1 = qkv GEMM 只算保留欄位（KV pass N=14,336 weights rows [INNER,3·INNER) → `kvc` + `expand_kv` scatter 入 `qkv[:, INNER:]`；Q pass N=7,168 weights rows [0,INNER) → `qc` + `expand_q` scatter 入 `qkv[:, :INNER]`）；bit2 = default chunk 8192→16384（explicit `--chunk` still wins）；default 0 = full GEMM path byte-identical。`g_micro_ok` fail-closed（alloc fail → 全 process flag off）。`p10_ws_free` free kvc/qc。`p11_attn_micro.cpp`（NIMNIM 原檔未改）2 個 pure-copy kernels：core SYCL only、no SLM、384×256=98,304 WI grid-stride、device pointers only、in-order queue。

## (B) 檔案

| patch | 內容 |
|---|---|
| `p74_adapted_micro_p10_long_dit.patch` | orig（8d38ce55）→ adapted（4bb0b243）的 unified diff（66 行 delta；**只有 micro 4 處**：include、`P10Ws` kvc/qc、chunk default、2×GEMM branch + `p10_ws_free`；可以直接 `patch -p1` 到 `xpu/phase10/p10_long_dit.cpp` 得 adapted） |
| `p74_micro_vs_full.diff` | adapted vs `micro_full`（patch 原樣套在含 flash 的 c2847ae8 上的結果）：94 行——就是被去掉的 4 段 flash context |
| `p74_build_p10.sh.diff` | build_p10.sh：link line 去掉 `src/p11_attn_flash.cpp`（只 `p10_long_dit.cpp + p11_attn_micro.cpp`）→ md5 0f209d9d…（同 patch-only 版） |
| `p74_p10_build.py.diff` | p10_build.py：去掉 flash 檔拷貝 loop（保留 micro loop）→ md5 7cba50bd…（同 patch-only 版） |

## (C) 驗證（B70）

- build：`icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p10_long_dit.cpp src/p11_attn_micro.cpp -o build/libp10dit.so -I /opt/intel/oneapi/dnnl/2026.1/include -L …/lib -ldnnl -Wl,-rpath,… -ldl` → **rc=0、0 errors**、4 warnings（既有 `'main' macro redefined` ×2、self-comparison ×2）；md5 `libp10dit.so 150c75a4328a8e4c0dbdde18f93ca816`、`libp6dit.so 667d4b389fc8a1f6a28c1b02079a6cec`；`nm -D` 有 `p10_*` + `p11micro::expand_q/expand_kv/micro_flags`。
- tiny-S smoke（S=128、M=2、50 layers）：micro=0/1/3 全 rc=0；**video/audio outputs 三者 bit-identical（relL2 0.0、max_abs 0.0）**；`P10_DUMP_QKVROPE`（layer 0）：**Q 欄 [0,7168) 917,504/917,504 0 diff**、V 欄 0 diff、K 欄 915,934 diff（design dead bytes：Q-pass 只寫 Q 欄並 re-rope K/V 欄；attention 只讀 `qf`=Q，下次 KV-pass 先重寫 K/V）。
- gated 1-step cell（1344×768/124f/S=37,740/res_multistep 1 step/seed 4242/TE 快取/`--stage dit`/P10_VSCALE=2^-12）：old 26,092.0 ms（attn 16,717.7/kv 3,619.0/mlp 3,434.4）；micro1 25,216.0（−876.0，−3.36%）；micro2 25,997.4（−94.6，−0.36%）；micro3 25,066.0（−1,026.0，−3.93%）；4 個 run latents 全部 bit-identical（relL2 0.0、cos 1.0、max_abs 0.0、finite）；VRAM peak 23,795 / 24,114 / 24,975 / 25,812 MiB（<28 GiB）；host avail min ≥27,155 MiB；power peak ≤383 W；temp ≤64 °C；**4×GATE PASS（rc=0、resets 0→0、oops 0→0、oom 0→0、zombies 0→0、healthy 3→3）**、0 事故、0 retry。
- host mirror `tests/test_attn_micro_py.py`（NIMNIM 原檔）本地重跑 4/4 PASS。
- 無 kernel/wrapper 語意改動（只係適配掉 flash context）；`P11_ATTN_MICRO=0` default = 原 validated old sidecar path（bit-identical 已由 4 個 real latents bit-identical 確認）。
- 詳細數據/限制/下一步：`XPU_PORT_PHASE74.md`；logs：`samples/p74_attn_micro/`；B70 `/tmp/xuan-xpu-p74` 保留；**未 commit**。
