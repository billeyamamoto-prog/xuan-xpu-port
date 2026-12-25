# Phase 23 — xuan → Intel XPU: NIMNIM fast-path safe GPU small-shape verification

Synthetic data only. No owner weights, no gold, no large shapes, one process /
one in-order queue per op, USM device buffers staged through `malloc_host` +
`queue::memcpy`, every custom kernel chunked to ≤ 98,304 work-items.

## Layout

| path | contents |
|---|---|
| `scripts/smoke_vpo.cpp` | vae-perf-opt GPU smoke driver: one op per process (`argv[1]`), compares the fast path to the module's host reference (`ref_*`) or a driver-side reference (linear / convT1d / swiglu / attnp / conv3d_f16). Prints `RESULT op=… relL2=… maxabs=… finite=… fastpath=TAKEN|FALLBACK PASS|FAIL … ms`. |
| `scripts/run_smoke_op.sh` | runs ONE op with pre/post `xpu-smi stats`, `dmesg Engine reset` count, zombie count, docker healthy count; aborts with rc 99 if a new `Engine reset` appears. |
| `scripts/devprobe.cpp` | device resource probe (NO kernel submit): `local_mem_size`, `max_work_group_size`, `max_work_item_sizes`, `max_compute_units`, sub-group sizes. |
| `scripts/matmul_probe.cpp` | standalone oneDNN matmul with the same explicit-stride descriptors (attnp shape) — proves the oneDNN descriptor usage is fine. |
| `scripts/pd_inspect.cpp` | host-only primitive-descriptor inspect: bf16 vs f16 conv3d impl (`jit:ir`) and scratchpad size (1344 B). |
| `scripts/bias_probe.cpp` | oneDNN matmul bias descriptor probes ({M,1} strides {1,0} / {1,1}) — accepted, relL2 1.5e-3. |
| `scripts/nobias_dbg2.cpp` | null-bias linear/conv1d fast-path check (before/after fix). |
| `scripts/devprobe2.cpp` | kernel-id enumeration attempt (kernel_bundle returns 0 without a submit). |
| `logs/` | per-op pre/post, RESULT logs, before/after-fix values, safety snapshots, incident timeline. |

## Key logs

| log | meaning |
|---|---|
| `logs/devprobe.log` | device query: local_mem_size=131072, max_work_group_size=1024, 256 CUs, sub-group 16/32 |
| `logs/op_<op>.log`, `logs/<op>_{pre,output,post}.txt` | per-op pre/post + RESULT (some op_*.log were refreshed after the fixes) |
| `logs/all_ops_afterfix.log` | all 9 BF16 ops after the fixes: 9 PASS, reset 21→21 |
| `logs/before_fix_recorded_values.txt` | the pre-fix numbers (convt1d 1.24, attnp 0.58, null-bias fallback) |
| `logs/op_conv3d_f16.log` | F16 conv3d: relL2 2.5e3, finite=NO, FAIL (first run) |
| `logs/incident_f16_engine_reset.txt` | F16 incident: L0 driver GPF + 2 xe engine resets (reset 21→23) |
| `logs/incident_nobias_dbg.txt` | host-only segfault of an ad-hoc debug binary (my test bug, no GPU reset) |
| `logs/dmesg_after_f16_incident.txt` | dmesg tail at the incident |
| `logs/b70_safety_{before,after_incident,final}.txt` | safety snapshots |
| `logs/static_check_sparse_attn.txt` | Sparse-attn static resource table and the gate decision (no launch) |
| `logs/nobias_afterfix.log` | null-bias fast paths now return ok=1 |

## Reproduce (B70)

```bash
# sync the phase23 snapshot to /tmp/xuan-xpu-p23 (xpu/phase23/snapshot -> p23)
source /opt/intel/oneapi/setvars.sh
cd /tmp/xuan-xpu-p23/p23_smoke
icpx -fsycl -O2 -std=c++20 -DXPU_USE_ONEDNN -DXPU_USE_XMX_KERNELS \
  -I /tmp/xuan-xpu-p23/xpu-vae-perf-opt/include -I /opt/intel/oneapi/dnnl/2026.1/include \
  smoke_vpo.cpp /tmp/xuan-xpu-p23/xpu-vae-perf-opt/src/vae_perf_opt.cpp \
  -L /opt/intel/oneapi/dnnl/2026.1/lib -ldnnl -o /tmp/p23bins/smoke_vpo
OUTDIR=/tmp/p23_smoke_logs bash run_smoke_op.sh conv3d
```

No owner weights, no model files, no large shapes. One process, one queue,
device pointers only, ≤ 98,304 WI per launch, VRAM < 2 GiB.
