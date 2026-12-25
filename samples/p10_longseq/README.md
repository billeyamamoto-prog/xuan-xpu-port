# Phase-10 long-sequence chunked run logs (B70, 2026-12-22)

Logs/timings collected on the B70 for `XPU_PORT_PHASE10.md`. See that report
for the analysis. Files:
- `dd2f.log` dense p6 (P5_ATTN=f16) S=884 nlayers=2 (parity baseline)
- `dc2.log` p10 chunked S=884 nlayers=2 chunk=512 (parity: bit-exact vs dense)
- `d39.log`/`c39.log` dense vs chunk S=4,838 nlayers=2 (bit-exact)
- `d39_50.log`/`c39_50.log` dense vs chunk S=4,838 50 layers (bit-exact; chunk 1.83 s vs dense 1.41 s)
- `c768.log` S=22,726 (768x768 124f) chunk 4096: blocks 12.26 s, ws 1,552 MiB
- `c124f.log` / `c124f_vs12.log` / `c124f_8192.log` S=38,710 (the true 1344x768 124f) chunk 4096/8192:
  27.0-27.5 s/step, peak VRAM 22,878 / 23,378 MiB (mon_38710*.log / mon_149k.log are xpu-smi samples)
- `c149k.log` (vscale 0.125 -> NaN) / `c149k_vs12.log` (vscale 2^-12 -> finite):
  S=149,184 synthetic, chunk 2048: 293.9 s, peak VRAM 26,745 MiB, ws 6,009 MiB
- `c149k_dump.log` layer-scan that found the NaN onset at layer ~35
- `parity.json` parity summary; `spark_ref.json` xuan-Spark/Sol torch reference quality numbers

Commands: see XPU_PORT_PHASE10.md §8 (repro) and xpu/phase10/{p10_build.py, make_inputs.py, p10_run.py, spark_ref.py}.
The B70 /tmp/xuan-xpu-p10 (src, build, logs) is transient; scripts are in the work tree.
