# Benchmark plan — xpu-vmm-staging-allocator

Run on B70 (Arc Pro B70 32GB, oneAPI DPC++ 2026.2). Gold: xuan reference
runtime (VmmPool / StaticArena / PipelinedWeightStreamer, read-only).

## Arena sub-allocation benchmarks

### Allocation throughput & alignment
- Configs: allocation sizes 64 B – 1 MiB, alignment 64 / 256 / 4096 B, arena
  capacity 1 GiB / 8 GiB / 29 GiB
- Metrics: alloc latency (ns/alloc), alignment correctness, internal
  fragmentation (used vs requested), out-of-space rate
- Procedure: repeated alloc/mark/reset cycles; measure steady-state
- Acceptance: alloc latency < 1 µs; alignment 100% correct; fragmentation < 5%

### Mark/reset reuse
- Configs: 1000 stage iterations, each allocating 10–100 temporary buffers then
  resetting to mark
- Metrics: reset latency, used-bytes after reset (must return to mark), no leak
- Acceptance: reset latency < 500 ns; used() == mark after every reset

## Pinned staging benchmarks

### H2D copy throughput
- Configs: tensor sizes 4 KiB – 256 MiB, single vs batched (h2d_batch)
- Metrics: GB/s effective bandwidth, copy latency, staging buffer reuse count
- Procedure: copy random data host -> device via pinned staging; compare to
  direct sycl::malloc_device + q.memcpy
- Acceptance: pinned staging bandwidth within 5% of direct q.memcpy; no pageable
  pointer used

## Memory budget benchmarks

### Budget enforcement
- Configs: budget 29 GiB, module plans summing to 25/28/30 GiB
- Metrics: record_alloc accept/reject correctness, over_budget() flag,
  remaining() accuracy
- Acceptance: allocations ≤ budget always accepted; allocations that would
  exceed budget rejected with error; state unchanged on rejection

## End-to-end pipeline memory

- Configs: full xuan-XPU pipeline (TE + DiT + video/audio VAE + fusion) at
  544p and 1088p, 17–124 frames
- Metrics: VRAM peak (allocator peak_bytes), total device bytes vs
  plan_device_bytes(), stage() count, OOM/Oops count
- Acceptance: VRAM peak < 29 GiB; no OOM/Oops; total allocated == sum of
  module plan_device_bytes() within headroom

## Acceptance (all)
- Arena sub-allocation: alignment correct, no overcommit, mark/reset exact
- Pinned staging: single q.memcpy per tensor, no pageable pointers, size limits
  enforced
- Budget tracker: < 29 GiB enforced, over-budget rejection, peak stats correct
- Integration: pipeline prepare() checks budget before allocating; StageRuntime
  stage() uses allocator for sub-allocation + staging
