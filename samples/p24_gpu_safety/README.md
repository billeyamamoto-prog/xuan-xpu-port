# Phase 24 — GPU safety samples (item 93)

This directory holds the Phase 24 (`XPU_PORT_PHASE24.md`) scripts and logs:

- `scripts/smoke_vpo_p24.cpp` — vae-perf-opt smoke driver (phase 23 driver +
  a `conv3d_f16gate` op proving the F16 fail-closed gate returns `false`
  before any oneDNN/GPGPU work).
- `scripts/smoke_sparse_attn.cpp` — xpu-sparse-attn small-shape GPU driver
  (`prep | scalar | xmx`; one shape per process, one in-order queue, USM
  device buffers, pinned host staging; host dense reference).
- `scripts/f16check_cpu.cpp` — exercises the **device** `f16_output_check`
  on the **CPU SYCL device** (no GPU work) with crafted f16 buffers:
  finite / NaN / Inf / -Inf / overflow / large-relL2 / phase-23 signature.
- `scripts/run_gated.sh` — runs ONE GPU job with pre/post xpu-smi, dmesg
  Engine-reset count, zombie, healthy-container snapshots; exits 99 on a new
  xe Engine reset (STOP), 98 on a new zombie; never retries.
- `logs/` — all B70 logs (pre/post/output for every gated run, host test
  logs, `b70_safety_before.txt` / `b70_safety_final.txt`,
  `static_check_sparse_attn_p24.txt`, `incident_rvq_teardown_segfault.txt`).

## Reproduce

```bash
# on the B70 (never rerun the F16 GPU path; it is fail-closed in code)
source /opt/intel/oneapi/setvars.sh
# host tests (no GPU):
icpx -fsycl -O2 -std=c++20 -I xpu-vae-perf-opt/include \
     xpu-vae-perf-opt/tests/test_vae_perf_opt.cpp xpu-vae-perf-opt/src/vae_perf_opt.cpp \
     -o test_vpo_host && ./test_vpo_host                 # 127/127 PASS
icpx -fsycl -O2 -std=c++20 -DXPU_USE_ONEDNN -DXPU_USE_XMX_KERNELS \
     -I xpu-vae-perf-opt/include -I /opt/intel/oneapi/dnnl/2026.1/include \
     xpu-vae-perf-opt/tests/test_vae_perf_opt.cpp xpu-vae-perf-opt/src/vae_perf_opt.cpp \
     -L /opt/intel/oneapi/dnnl/2026.1/lib -ldnnl -o test_vpo_onednn   # 115/115 PASS
# f16 output check device kernel on CPU SYCL device (no GPU):
icpx -fsycl -O2 -std=c++20 -DXPU_USE_ONEDNN -DXPU_USE_XMX_KERNELS \
     -I xpu-vae-perf-opt/include -I xpu-vae-perf-opt/src \
     -I /opt/intel/oneapi/dnnl/2026.1/include \
     f16check_cpu.cpp -L /opt/intel/oneapi/dnnl/2026.1/lib -ldnnl -o f16check_cpu
./f16check_cpu                                         # 11/11 PASS
# sparse-attn scalar/XMX small shapes (GPU; gated — one process each):
icpx -fsycl -O2 -std=c++20 -I xpu-sparse-attn/include \
     smoke_sparse_attn.cpp xpu-sparse-attn/src/attn_sparse_xpu.cpp -o smoke_sparse_xmx
icpx -fsycl -O2 -std=c++20 -DXPU_SPARSE_FORCE_SCALAR -I xpu-sparse-attn/include \
     smoke_sparse_attn.cpp xpu-sparse-attn/src/attn_sparse_xpu.cpp -o smoke_sparse_scalar
bash run_gated.sh sparse_scalar smoke_sparse_scalar scalar 128 1 128 1.0
bash run_gated.sh sparse_xmx    smoke_sparse_xmx    xmx    128 1 128 1.0
```

## Headline results

| run | shape | relL2 | finite | reset 23→ | result |
|---|---|---|---|---|---|
| vpo BF16 ×9 | phase-23 small shapes | 0 – 2.32e-3 | yes | 23→23 | 9/9 PASS |
| vpo F16 gate | conv3d F16 | n/a | n/a | 23→23 | PASS (FALLBACK, fail-closed) |
| sparse scalar | S=128 H=1 D=128 | 2.2403e-3 | yes | 23→23 | PASS |
| sparse xmx | S=128 H=1 D=128 | 2.2403e-3 | yes | 23→23 | PASS |
| sparse scalar | S=256 H=2 D=128 | 2.2675e-3 | yes | 23→23 | PASS |
| sparse xmx | S=256 H=2 D=128 | 2.2675e-3 | yes | 23→23 | PASS |

No new xe Engine reset (count stays 23), no Oops, 0 zombie, owner containers
healthy, GPU idle after.  The only host-side anomaly was the intermittent
`rvq` smoke-op teardown segfault (rc=139 after RESULT), also present with the
Phase 23 binary — documented in `logs/incident_rvq_teardown_segfault.txt`.
