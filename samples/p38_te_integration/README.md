# Phase 38 samples — TE mmap/ILP integration into superbuild + real-weights parity re-verification

工作樹 `xuan-xpu-port`（未 commit）。報告：`XPU_PORT_PHASE38.md`。
snapshot：`/tmp/xuan-xpu-p38`（cp -a of `/tmp/xuan-xpu-p37`；**已清除**；p37/p36 保留）。

## 內容

| 路徑 | 內容 |
|---|---|
| `scripts/host_mmap_reader_test.cpp` | CPU-only：SafetensorsView mmap/pread fallback、bounds、關檔、錯誤路徑、RSS |
| `scripts/host_gemm_modes_test.cpp` | CPU-only host stub：scalar vs ilp/ilp2/vec/coal parity |
| `scripts/{te_parity_p26.cpp,run_gated_p36.sh,parity_p36.py,mon_vram.sh,probe_mmap_test.cpp,rss_probe.cpp}` | 驅動 / gate / parity / VRAM 監控（Phase 26/36 沿用） |
| `logs/b70/` | 所有 gated run 的 pre/output/post + vrammon + host test logs + parity json |
| `results/parity_matrix_p38.json` | 機器可讀矩陣 |
| `xpu/phase38/patches/p38_te_host_tests_and_parser_err.patch` | TE 樹 patch（相對 phase37 snapshot） |
| `xpu/phase38/patches/p38_superbuild_ctest_te_host_tests.patch` | superbuild CTest 註冊兩個 TE host test |
| `xpu/phase38/work/xpu-qwen3vl-encoder/` | phase38 樹 |

## 一句話

Phase 37 snapshot 的 `xpu-qwen3vl-encoder` 已含 Phase 26 gold-faithful 與 Phase 36 mmap/ILP；
superbuild `b70` preset 建置兩個 TE target rc 0；host tests 2/2 PASS；B70 真 weights
S=7/16/30 scalar 與 ilp（及 S=7 vec/ilp2/coal）parity 與 Phase 26/36 **bit-identical**
（ilp 7.403e-6/4.736e-6/2.084e-6；scalar 8.333e-6/3.713e-6/1.170e-6）；S=512 ilp 68.97 s、
25.24 GiB、bit-identical；0 reset（27→27）。預設維持 scalar（ILP 可安全作為可選快路）。
