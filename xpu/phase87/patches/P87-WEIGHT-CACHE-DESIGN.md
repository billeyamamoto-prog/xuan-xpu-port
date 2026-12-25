# P87 design — vendor weight-copy cache (`P11_VAE_WEIGHT_CACHE`, default OFF) — honest assessment: ~0 wall

Phase 86 measured (item 360): inside the 55.407 s decode, CPU enqueue is only 4,175.4 ms (7.54 %);
51,231.5 ms (92.46 %) is device-async queue wait. Within the enqueue, the eager int8-linear body
(`op.ck.int8_linear` 2,875.7 ms minus its measured sub-ops 2,075.8 ms) leaves **799.9 ms of
un-instrumented eager body** = the per-call `weight.to(device).contiguous()` +
`weight.T.contiguous()` staging + scale-back loop + bias add, repeated over **8,064 linear calls**
(2,016 block-forwards × 4 linears).

## Where the copies actually live (matters for feasibility)

The XPU runtime backend was CONFIRMED in Phase 86 (runtime probe, not assumption):
`comfy_kitchen.registry.get_implementation("int8_linear", kwargs)` →
**`comfy_kitchen.backends.eager.quantization.int8_linear`** (eager backend; the triton int8_linear
is not selected on XPU). The per-call weight staging lives INSIDE that function — i.e. inside the
**comfy_kitchen package in the owner venv**, which is read-only:

| Layer | File (exact target if ever patched) | Reachable from the p87 tree? |
|---|---|---|
| int8-linear dispatch | `comfy_kitchen/backends/eager/quantization.py::int8_linear` (owner venv site-packages) | **NO** — venv is owner read-only; a change here needs an explicit owner venv-policy decision (a tree-local `comfy_kitchen` shadow earlier on `sys.path` would be a venv-equivalent change and is NOT proposed) |
| vendor ops wrapper | `comfy/ops.py::TensorWiseINT8Layout.linear_input_act` → `comfy_kitchen.int8_linear(...)` (vendor tree, snapshot-patchable) | YES but **useless for the cache**: the copies happen inside ck's function; pre-staging from the caller cannot remove ck's own per-call `weight.to().contiguous()` / `weight.T.contiguous()` (passing a pre-transposed tensor just moves which side is non-contiguous — one device copy either way) |

**Therefore the cache is NOT implementable on the current path without an owner venv-policy change.**
This is a stronger statement than the M1.4 rescope notes' "vendor ops layer" option — the vendor ops
layer cannot deduplicate work that happens inside the callee.

## What the cache would save if the venv policy ever allowed it

| Component | Enqueue | Device | Wall |
|---|---|---|---|
| `weight.to(device).contiguous()` (weight already device+contiguous) | part of 799.9 ms; `.to()`/`.contiguous()` on an already-satisfied tensor are **no-ops returning self** in torch — near-zero | ~0 | ~0 |
| `weight.T.contiguous()` (real transposed copy per call; decoder int8 weights ≈ 0.9 GB total per full weight pass) | the bulk of 799.9 ms | ≈ 0.9 GB × 56 group-forwards ≈ 50 GB @ ~800 GB/s ≈ **0.06–0.1 s device** | ~0.06–0.1 s at best |
| scale-back loop / bias add | NOT cacheable (per-call activation-dependent math) | stays | — |

**Expected wall impact ≈ 0** (Phase-86's own conclusion): the decode is GPU-bound at 92.46 %
device-async, so removing ~0.8 s of ENQUEUE does not shorten the critical path — the queue already
runs ~50 s of device work ahead of the enqueue thread. The only wall-visible crumbs are the ~0.06–0.1 s
of device transposed-copy traffic. Both effects are far below the ±1–2 s run-to-run noise of this stage
(Phase 83 §4.3), i.e. **unmeasurable in a single gated run**.

## Proposed design (only if the team decides to carry it despite ~0 wall)

- Toggle: `P11_VAE_WEIGHT_CACHE=1`, default OFF (unset ⇒ byte-identical legacy eager path).
- Target: `comfy_kitchen/backends/eager/quantization.py::int8_linear` — wrap the two weight-staging
  expressions in a module-level cache `dict[id(weight)] → (w_c, wt_c)` (weak-note: key by
  `weight.data_ptr()` + shape + dtype + device, not `id()` alone, to be safe against tensor reuse;
  clear the cache in the same places the runner clears other VAE state).
- Parity: identical numerics (same tensors, same math — only the staging copies are deduplicated);
  expected frames relL2 = 0 vs baseline.
- VRAM: +~0.9 GB (transposed int8 copies of the decoder's ~0.9 GB of int8 weights), peak ≈ 7.3 GiB
  < 28 GiB ✓ (this corrects the older +3.6 GB estimate, which assumed a bf16 DEQUANT cache — Phase 86
  proved there is NO dequant on the XPU eager path; the weights stay int8 into `torch._int_mm`).
- Verification if carried: one gated run, byte-identical outputs (mp4/wav/npy anchors), decode within
  noise of 55.4 s, VRAM peak ≈ 7.3 GiB; expect NO wall change (state that in the report).

## Recommendation

**Do not carry it.** Expected wall ~0 (below measurement noise), the change lives in the owner venv
(policy escalation), and the p87 streaming mux already captures the practical post-decode savings.
Keep this document as the record of WHY (Phase 86 enqueue arithmetic + the callee-location argument),
so the lever is not re-proposed without new evidence (e.g. a future run where the queue actually
starves — checkable via the Phase-86 profiler: enqueue wall approaching decode wall).
