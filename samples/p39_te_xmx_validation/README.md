# Phase 39 samples — NIMNIM TE XMX/bf16 fast-path 安全 B70 驗證（probe → kappa → parity）

工作樹 `xuan-xpu-port`（未 commit）。報告：`XPU_PORT_PHASE39.md`。
snapshot：`/tmp/xuan-xpu-p39`（`cp -a /tmp/xuan-xpu-p37`；**本階段結束已清除**；p37/p36 保留）。

## 內容

| 路徑 | 內容 |
|---|---|
| `logs/` | 所有 gated run 的 pre/output/post、xpu-smi vrammon、host test/ctest/build logs、probe 執行、dmesg incident excerpt |
| `results/parity_matrix_p39.json` | 機器可讀矩陣（Stage A / Stage B / Stage C / incident） |
| `results/p39_s{7,16,30}_{i8scalar,xmxbf16}_parity.json` | 個別 parity 結果（relL2/maxabs/corr/finite） |
| `scripts/` | 驅動 `te_parity_p26.cpp`、gated runner `run_gated_p36.sh`、`parity_p36.py`、`mon_vram.sh`（Phase 26/36/38 沿用，本階段未改） |
| `xpu/phase39/work/xpu-qwen3vl-encoder/` | final TE 樹（NIMNIM overlay + p38 parser-err + API/整合修正 + probe 擴充） |
| `xpu/phase39/patches/p39_te_xmx_fastpath_integration.patch` | TE 樹 patch（相對 phase37 snapshot 的 `work/xpu-qwen3vl-encoder`） |
| `xpu/phase39/patches/p39_superbuild_ctest_te_host_tests.patch` | superbuild CTest 加兩個 p38 host test 名（p37 snapshot 沒有） |

## 一句話

NIMNIM TE1 整合進 `/tmp/xuan-xpu-p39`，host tests 4/4 + superbuild ctest 6/6 PASS；Stage A
`i8scalar`（無 XMX）S=7/16/30 relL2 **1.795e-2 / 1.378e-2 / 1.391e-2**（κ≈5.3–6.9，>5e-3 →
w8a8/int8 語意達不到 gate）；原版 probe **PASS**（int8 8×16×32 4.3e-8；bf16 16×16×16 0.0；reset 27→27）；
`xmxbf16` S=7/16/30 relL2 **5.91e-4 / 5.80e-4 / 6.31e-4 ≤5e-3**、encode 8.26/1.21/1.38 s、VRAM 25.10 GiB（S=7）、
reset 27→27。**但其後擴充 probe 觸發 engine reset 27→29 已停手**（bf16 32×64×32 tile 在 2026.2.1
編譯器 JIT 編不起來：缺 `PackedB_ColumnMajor_SG16_32x64_i16_64` builtin；改 preference 為 16×16×16
後再跑擴充 probe → reset）。`xmxi8` 真 weights 沒有跑。詳見報告 §5/§6。
