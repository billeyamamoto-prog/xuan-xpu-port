# Phase 65 patches — runner-only fixes (no kernel/wrapper/harness source change)

Phase 65 是「正式 scripted gated R=64 單次 run」的驗證階段。**Kernel、wrapper、harness
原始碼完全沒有改**：`/tmp/xuan-xpu-p65` 的 `src/dit_perf_opt.cpp`（md5 e7099f87…）、
`src/xpu_p57_fused_small_test.cpp`（md5 a2b90fbc…）、`include/.../dit_perf_opt.hpp`
（md5 742bd96e…）都與 Phase 64 validated tree byte-identical。

本階段只修 **runner scripts**（原本 p64 的 bug：runner 傳了 `--S 128` 但沒有傳 `--Sp`，
harness 保持預設 `Sp=64 < S=128` → `bad case dims` rc=3，在任何 queue/wrapper 之前就 return）。

## 檔案

| patch | base → new | 內容 |
|---|---|---|
| `p65_run_minharness_script.patch` | `samples/p64_minharness/p64_run_minharness.sh`（efb2efcb…）→ `samples/p65_minharness/p65_run_minharness.sh`（81c7bfbf…） | (1) **加入 `--Sp`**（第 6 個 positional，預設 128）並與 `--S`、`--row-offset`（第 7 個，預設 0）一齊傳給 native harness（`--mlp --R <R> --mlp-blocks <n> --S <S> --Sp <Sp> --row-offset <ro> --dump-rows`）；(2) 目錄改 `/tmp/xuan-xpu-p65`、binary 改 `xpu_p65_minharness_native`、tag 預設 `minharness_mlp_R64_p65`、timeout 預設 180 s（INT + 45 s KILL grace 不變）；(3) monitor 加讀 GPU power / core temperature / memory util / compute util、free -m、uptime、leftover process count；(4) baseline gate：resets/Oops/OOM/zombies 必須全 0，否則 exit 4 唔跑；(5) after gate：比對 resets/oops/oom/zombies before/after、`rc==0`、`SUMMARY: gate failures=0`、`RESULT R=<R>` 存在 → `GATE: PASS` 否則 `GATE: FAIL` exit 1（明確禁止 retry）。 |
| `p65_build_minharness_script.patch` | `samples/p64_minharness/p64_build_minharness.sh`（e02a0af5…）→ `samples/p65_minharness/p65_build_minharness.sh`（b1489eac…） | 只改目錄/binary 名（`/tmp/xuan-xpu-p65`、`xpu_p65_minharness_{preflight,native}`），並加印 ASan symbols / DeviceSanitizer strings 數目（native 應為 0）。同一 icpx 2026.2.1 命令（ASan -O0 preflight；-O2 native）。 |
| `p65_preflight_script.patch` | `samples/p64_minharness/p64_preflight.sh`（3f782fcd…）→ `samples/p65_minharness/p65_preflight.sh`（c0e6a842…） | `--no-gpu` ASan preflight：改目錄/binary；**新加 `--S`/`--Sp`/`--row-offset`/`--rehearse`/`--dump-rows` 的 argv 形狀**（`RROWS=… SEQ=… SP=… REHEARSE=1 bash ./p65_preflight.sh`）→ 先在 CPU 上驗證正式 runner 的 argv 會被 harness 正確 parse（唔用 GPU）。 |
| （source） | 無 | `src/`、`include/` 與 p64 byte-identical（md5 見上）；`sim_p64_caps` 沿用 p64。 |

## 已驗證

- `bash -n` 三個 script 全部語法 OK。
- B70 build：preflight rc=0、native rc=0、0 errors、8 warnings（全係原有 `local_accessor::get_pointer()` deprecated）；native `nm | grep -ci __asan`=0、`strings | grep -ci DeviceSanitizer`=0；preflight asan syms=688。
- ASan `--no-gpu --mlp --R 1 --S 128 --Sp 128` → rc=0 wall 1.27 s、gate failures=0（host ref 唔碰 device）。
- `--no-gpu --mlp --R 64 --S 128 --Sp 128 --rehearse --dump-rows` → rc=0、REHEARSE launches kv=922 / mlp=128、bounds ok=1（`--Sp 128` 的真實 parse 驗證，CPU only）。
- 正式 GPU run：`minharness_mlp_R64_p65`（tag 新）→ rc=0、wall 6.745 s、gate failures=0、resets 0→0、Oops 0→0、OOM 0→0、zombies 0→0、healthy 3；詳見 `XPU_PORT_PHASE65.md`。

## 注意

- `--Sp` 必須 ≥ `S` 且 `row_offset + R <= Sp`；R=64、S=128、Sp=128、row_offset=0 合法。
- p64 樹（`/tmp/xuan-xpu-p64`、`samples/p64_minharness/`、`xpu/phase64/patches/`）未改；p63/p62 亦未改。
- 未 commit。
