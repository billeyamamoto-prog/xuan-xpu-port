# Phase-12 Spark/Sol block-sparse attention samples (B70, 2026-12-22)

Evidence for `XPU_PORT_PHASE12.md`. Files:

- `results.json` — all measured numbers (correctness, p10 1-layer quality,
  p10 timings, steady-state derivation, sidecar probe, codegen finding).
- `logs/final_synth.log` — SYCL Spark vs torch dense/spark_ref and
  xuan-exact reference (xuan_ref.py) on synthetic S=256/H=8 and S=1024/H=8.
- `logs/final_real_sem.log` — real layer-0 qkv (S=884, H=56, from a p10
  `P10_DUMP_QKVROPE` layer-0 dump) quality table + semantics edge cases
  (partial last block, topk 0, sink blocks, include_tail=0, xuan cap).
- `logs/p10_integration.log` — phase-10 chunked DiT dense vs Spark (P10_ATTN=spark
  SPARK_TOPK=...) per-layer timings and 1-layer quality at S=884 / 4838 /
  37,740 / 149,184.

Notes: the B70 /tmp/xuan-xpu-p12 build dir (sources, .so, inputs, outputs) is
transient and was cleaned after the runs; scripts are in `xpu/phase12/`
(`p12_prep.py`, `build_p12.sh`, `p12_test.py`, `p12_cmp_xuan.py`,
`p12_real_qkv.py`, `p12_sem.py`, `p12_p10_run.py`, `p12_sdp_probe.cpp`,
`xuan_ref.py`, `dbg_*.py`), the B70 rebuild is documented in
`XPU_PORT_PHASE12.md` §7.
