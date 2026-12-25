# Phase 21 patches (relative to xpu/phase20/snapshot/)

`xpu/phase21/snapshot/` = `xpu/phase20/snapshot/` + these changes (the phase-20
snapshot carries the phase-19 snapshot; `xpu/phase21/snapshot/xpu-bf16-attn/`
is the fixed module and `xpu/phase21/snapshot/p21_smoke/` is the new smoke
driver). Each patch is a unified diff that applies with `git apply -p1` from a
copy of `xpu/phase20/snapshot/` (verified: applying all four reproduces the
phase-21 snapshot byte-for-byte).

| patch | contents |
|---|---|
| `p21_xpu-bf16-attn_src_xpu_bf16_attn.cpp.patch` | **Fix for the phase-20 bf16-attn crash.** Replaces the phase-20 `bf16_flash_kernel` (the one that segfaulted the host and triggered 2 xe BCS engine resets) with `bf16_flash_kernel_scalar`: no SLM (`local_accessor` gone), no barrier, one work-group per (q-row, head) output row, `lws` d-elements per work-group, `gws = S*H*lws <= 98,304` enforced on the host. Adds `bf16_flash_launch_plan()` (host-side CPU-auditable plan), re-validates `lws` against the real device `max_work_group_size` before submit, guards `acc[16]` bounds (`nd <= 16`), and returns an empty event (not a submit) when the plan is rejected. **Also fixes the host reference `bf16_flash_reference_f32` loop bound** `for (t = 0; t <= s || !causal; ++t)` — that expression is always true for non-causal (infinite/OOB) and OOB for causal; the correct bound is `t < (causal ? s+1 : S)`. That host-reference bug was the actual cause of the two host-user segfaults observed in phase 21 before the fix (dmesg 94019/94077); it was latent in phase 19/20 and only surfaced when the kernel stopped crashing first. The phase-13e joint_matrix fast path (32x64x32, B70-validated in phase 13e) is kept behind the opt-in `XPU_BF16_ATTN_USE_XMX_FASTPATH` macro (D == 128, non-causal, bf16 output) and is **not** enabled by default. |
| `p21_xpu-bf16-attn_include_xpu_bf16_attn.hpp.patch` | Adds the `LaunchPlan` struct and the two `bf16_flash_launch_plan(...)` declarations (host-side plan/audit API). No change to the existing `launch_attn_bf16_flash_xpu` / `bf16_flash_reference_f32` / `Bf16AttnConfig` API. |
| `p21_new_p21_smoke_smoke_attn.cpp.patch` | New file `p21_smoke/smoke_attn.cpp`: tiered small-shape GPU smoke driver (tiers 1–7: S=16/32/64/256, H=1–2, D=16/32/64/128, causal and non-causal) vs the host reference; `--plan` CPU-only audit; cooperative `wait_and_throw`; one process, one queue, pinned staging; prints the launch plan before every submit. |
| `p21_new_p21_smoke_smoke_common.hpp.patch` | New file `p21_smoke/smoke_common.hpp`: phase-21 harness helpers (same synthetic-data/metrics helpers as phase 20 plus `PinnedBuf` malloc_host staging and 2 GiB / 98,304 caps). |

## What changed vs phase 20, in one paragraph

Phase 20's `bf16_flash_kernel` (committed into the phase-20 snapshot) took two
`local_accessor<__hip_bfloat16,2>` tiles of 64x128 bf16 (2 x 16 KiB) and had
every work-item read/write the same local offsets with no barrier and no
work-item partition, launched as `nd_range<1>(gws=S*H, lws=64)` with no cap.
On B70 the first smoke run crashed the host process (SIGSEGV, exit 139) and
the device logged two `xe ... Engine reset: engine_class=bcs` events. Phase 21
removes SLM from this kernel entirely: one work-group (lws d-elements) per
(q-row, head), each work-item does its own online softmax over K/V rows read
from global memory — no `local_accessor`, no barrier, no cross-item state —
`gws` is capped at 98,304 by the host plan, and the launch size is checked
against the device's `max_work_group_size` before the submit. The host
reference's loop-bound bug (infinite for non-causal) is fixed at the same
time — it was a second, independent cause of host segfaults (dmesg
94019/94077, after the kernel was already fixed).

## Status of the phase-13e prototype

`xpu/phase13/xpu_bf16_attn/` (B70-validated in phase 13e: S=11221 finite,
relL2 1.47e-3 vs host fp32, 4261 ms/call, 32x64x32 joint_matrix kernel with
`AttnFast32Slm`, ~112 KiB SLM) is ported into the phase-21 source behind the
opt-in `XPU_BF16_ATTN_USE_XMX_FASTPATH` macro. It is NOT the default path and
was NOT exercised on GPU in phase 21 (the phase-21 GPU runs used the scalar
no-SLM kernel only — one engine-reset budget, small shapes). The phase-13e
kernel is a different kernel (SLM struct, 64 threads/WG, sub-group
joint_matrix) and should be its own gated step in phase 22.

Safety rules used throughout: device pointers only into kernels; `malloc_device`
+ `malloc_host` pinned staging; one process, one `sycl::queue`; single launch
work-items <= 98,304; VRAM < 2 GiB; synthetic data only (no owner weights, no
model files).
