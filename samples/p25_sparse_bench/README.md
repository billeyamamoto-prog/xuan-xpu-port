# Phase 25 — xpu-sparse-attn large-shape performance benchmark (item 95)

This directory holds the Phase 25 (`XPU_PORT_PHASE25.md`) scripts and logs:

- `scripts/bench_sparse_p25.cpp` — large-shape benchmark driver (`xmx | scalar | prep`;
  one shape per process, one in-order queue, device USM + pinned host staging,
  synthetic data; prints budget, warm-up time, per-iteration prep/fused/total
  ms, exact_cnt distribution, finite check, optional bounded dense reference).
- `scripts/smoke_sparse_attn_p24.cpp` — phase 24 small-shape driver (unchanged)
  used for the Step 1 sanity re-run.
- `scripts/proxy_dump.cpp` — prep-only dump of workspace proxy/means hashes
  (orig vs optimized prep comparison).
- `scripts/run_gated_p25.sh` — single GPU job wrapper (pre/post xpu-smi, dmesg
  Engine-reset count, zombie, healthy-container snapshots; exits 99 on a new
  xe Engine reset, 98 on a new zombie; never retries). Identical to the Phase
  24 wrapper (log dir default set to `/tmp/xuan-xpu-p25/logs`).
- `logs/` — all B70 logs: `<label>_{pre,output,post}.txt` for every gated run
  (`p25_sanity*`, `p25_xmx_*`, `p25_scalar_*`, `p25_opt_*`, `p25_orig_*`,
  `p25_prep_only_37740`, `pdump_*`), plus `b70_safety_final.txt`.

## Reproduce (on the B70)

```bash
source /opt/intel/oneapi/setvars.sh
cd /tmp/xuan-xpu-p25
# phase 25 snapshot (phase 24 snapshot + optimized prep patch)
icpx -fsycl -O3 -std=c++20 -I snapshot/xpu-sparse-attn/include \
     bench_sparse_p25.cpp snapshot/xpu-sparse-attn/src/attn_sparse_xpu.cpp \
     -o bins/bench_sparse_xmx
icpx -fsycl -O3 -std=c++20 -DXPU_SPARSE_FORCE_SCALAR -I snapshot/xpu-sparse-attn/include \
     bench_sparse_p25.cpp snapshot/xpu-sparse-attn/src/attn_sparse_xpu.cpp \
     -o bins/bench_sparse_scalar
# one shape per process, gated:
OUTDIR=/tmp/xuan-xpu-p25/logs bash run_gated_p25.sh p25_opt_xmx_37740_32_128_t010 \
     bins/bench_sparse_xmx xmx 37740 32 128 0.10 3
```

## Headline results

| run (mode) | S,H,D | topk | prep (ms) | fused (ms) | total (ms) | finite | relL2 vs dense ref | reset |
|---|---|---|---|---|---|---|---|---|
| sanity xmx | 128,1,128 | 1.0 | 0.44 | 0.19 | 0.62 | yes | 2.2403e-3 (p24 driver) | 23→23 |
| sanity scalar | 128,1,128 | 1.0 | 0.44 | 1.49 | 1.93 | yes | 2.2403e-3 | 23→23 |
| sanity xmx | 256,2,128 | 1.0 | 1.14 | 0.29 | 1.43 | yes | 2.2675e-3 | 23→23 |
| sanity scalar | 256,2,128 | 1.0 | 1.14 | 2.89 | 4.03 | yes | 2.2675e-3 | 23→23 |
| orig xmx | 1024,32,128 | 0.10 | 5.93 | 2.24 | 8.17 | yes | 8.5289e-1 (rows=32) | 23→23 |
| opt xmx | 1024,32,128 | 0.10 | 0.265 | 2.57 | 2.84 | yes | 8.5308e-1 (rows=16) | 23→23 |
| orig scalar | 1024,32,128 | 0.10 | 4.52 | 10.82 | 15.34 | yes | 8.5307e-1 (rows=16) | 23→23 |
| orig xmx | 4838,32,128 | 0.10 | 58.84 | 8.86 | 67.72 | yes | 9.4375e-1 (rows=8) | 23→23 |
| opt xmx | 4838,32,128 | 0.10 | 1.35 | 8.70 | 10.23 | yes | 9.4433e-1 (rows=4) | 23→23 |
| orig scalar | 4838,32,128 | 0.10 | 58.91 | 86.32 | 145.17 | yes | 9.4422e-1 (rows=4) | 23→23 |
| orig xmx | 37740,32,128 | 0.10 | 3662.40 | 1237.92 | 4900.33 | yes | n/a | 23→23 |
| **opt xmx** | **37740,32,128** | **0.10** | **69.78** | **1226.03** | **1295.81** | **yes** | n/a | **23→23** |
| opt xmx | 37740,32,128 | 0.20 | 69.79 | 1401.95 | 1471.74 | yes | n/a | 23→23 |
| opt scalar | 37740,32,128 | 0.10 | 69.79 | 6133.27 | 6203.06 | yes | n/a | 23→23 |

Reference numbers: dense sidecar attention 0.50 s/layer (task) / 0.327 s/layer
(phase 12) @ S=37,740; old Spark 8.70 s/layer.

No new xe Engine reset (count stays 23), no Oops, 0 zombie, owner containers
healthy, GPU idle after.  No crash / segfault in any p25 run.
