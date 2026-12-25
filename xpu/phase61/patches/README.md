# Phase 61 patches

Phase 61 is a **validation phase** of the Phase 60 final tree (F1+F7+F8+F9).
No source change was made in Phase 61: `/tmp/xuan-xpu-p61` is a `cp -a` of
`/tmp/xuan-xpu-p60` with `runs/` cleared, and the source md5 is identical to
the Phase 60 final build:

- `src/dit_perf_opt.cpp`  md5 `dd7215aad3be2f8a32b3983374ca4335`  (== p60 final)
- `include/xpu_dit_perf_opt/dit_perf_opt.hpp`  md5 `742bd96e4178a2f6c1cafa5b9b5bfd01`  (== p60 final, doc-only changes)
- `src/xpu_p57_fused_small_test.cpp`  md5 `c96ff46acded368c629f35a8b43febad`  (== p59/p60, unchanged)

Files here:

- `p61_tree_vs_p60.diff` — **empty** (0 bytes): proves the p61 tree == the
  Phase 60 final (F8/F9) tree, byte-identical source.
- `p61_scripts_vs_p60.patch` — the p61 runner/build/preflight scripts
  (adapted from the p60 scripts: tree path `/tmp/xuan-xpu-p61`, binary names
  `xpu_p61_minharness_{native,preflight}`, tag `minharness_kv_p61`; the F8/F9
  source change itself is `xpu/phase60/patches/p60_dit_perf_opt_parallel_kernels.patch`).

The F8/F9 fix (1 work-group per output element + SLM int64 tree reduce in
`launch_fused_qkv_gemm_tile`) therefore lives in `xpu/phase60/patches/` and in
`samples/p61_minharness/tree/dit_perf_opt.cpp`.
