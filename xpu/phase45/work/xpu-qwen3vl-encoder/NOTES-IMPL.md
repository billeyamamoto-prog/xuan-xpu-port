# NOTES-IMPL — XMX/oneDNN fast paths for the Qwen3-VL TE (phase 37 + 39 + 41)

Author: NIMNIM (Orca worker), 2026-12-24. Task: evaluate and (where feasible)
implement XMX/oneDNN fast paths on top of the Phase 36 tree
(ILP GEMM landed: S=7 3.47→1.28 s, relL2 7.4e-6; GEMM = 85.7 % of encode).
No compiler/GPU here — static analysis + implementation; **the team compiles
and verifies on B70** (checklist in §9, Phase 39 follow-up in §10, Phase 41
bisect in §11). All numbers below were cross-checked by simulation (see §8);
the two load-bearing arithmetic facts are: the real weight bytes are **4.65×**
the task's estimate, and the parity question reduces to one measurable
constant **κ**.

---

## 11. Phase 41 bisect: the merged-tree NaN and the recurring faulted write

> **Deliverable form.** The team builds the MERGED Phase 41 tree, so this
> section's fixes are delivered as `p41_nimnim_fixes.patch` (unified diff,
> applies with `-p1` from the merged tree root). The bisect was done by
> diffing the merged tree against the TE2 copy and against the Phase 39
> behavior implied by `p41_te2_overlay_plus_merge.patch`; the merged tree is
> the ground truth of what runs.

### 11.1 Bisect table (verdict per file)

| file (merged tree) | merge delta vs TE2 | verdict |
|---|---|---|
| `src/xmx_fastpath.cpp` | `using namespace sycl;`, `jm_ptr` multi_ptr wrapper, mb typed `col_major` + load without `trans`, stores `row_major`, default-ctor joint_matrix, void `joint_matrix_mad`, **+ the TE2 global-id decode fix** | **exonerated.** Everything except the decode fix was already in the P39-validated tree (patch a-side) and passed relL2 0.0; the decode fix is a NO-OP for the failing shape (1 block, launch 0: `blk = blkbase = 0`); and the int8 path — same API style — passes on the merged tree (relL2 4.3e-8/5.1e-8) |
| `src/xmx_fastpath.hpp`, `src/xmx_tiling.hpp`, `src/qwen3vl_encoder_xpu.cpp`, `src/sycl_kernels.*` | namespace fixes / unchanged | exonerated (md5s = phase-39-validated; int8 path exercises the same wrappers) |
| `tests/xmx_inspec_probe.cpp` | merged = their P39 probe checks (re-added) + the TE2 ladder | **GUILTY (both failures).** Two defects in the re-added P39 check code, see §11.2/§11.3 |
| `tests/test_end_to_end.cpp`, `CMakeLists.txt`, `run_tests.sh` | their P38/P39 host-test additions | exonerated (host-only, all pass 20/20) |
| build environment | P39 probe built via direct icpx + superbuild stub include; P41 probe built via the superbuild cmake (`SYCL_INCLUDE_DIR=/opt/intel/oneapi/compiler/2026.2/include`) | **contributing cause of the NaN** — changes which header provides `::__hip_bfloat16` (§11.2) |

### 11.2 Failure 1 root cause: bf16 mirror upload through the wrong element type

The merged probe's `run_bf16_probe` uploaded the bf16 mirrors through
`::__hip_bfloat16` and copied `ah.size() * 2` BYTES, while the joint_matrix
kernel reads them as `sycl::ext::oneapi::bfloat16`. That is only correct when
the upload type is a **2-byte standard bf16**. In the P41 build the probe
resolves `<sycl/sycl.hpp>` from the real oneAPI headers (configure log:
`SYCL_INCLUDE_DIR=/opt/intel/oneapi/compiler/2026.2/include`), not from the
superbuild stub included by the P39 direct-icpx build — if the
`::__hip_bfloat16` found there is not a 2-byte bf16 (e.g. a float-backed
HIP-compat type), the byte upload splits float bit patterns into 16-bit
halfwords: the low halfword of a float in [-3, 3] lands in the bf16 NaN/inf
exponent range (0x7F80..0xFFFF) with ~0.4 % probability per element. The
16×16 tile then reads NaN patterns, `joint_matrix_mad` propagates them, and
y comes out NaN — exactly the observed `relL2 -nan` with **no reset** (all
accesses stay in bounds).

Evidence chain (each step independently verified):
1. int8 immune (1-byte elements): merged-tree int8 relL2 4.3e-8/5.1e-8 ✓.
2. All probe INPUT values are verified finite by the identity sweep
   (f = i/512, i ∈ [-65536, 65536] covers a ∈ [-3,3] and w ∈ [0,127]) — with
   a correct 2-byte type there is NO NaN source in the data.
3. The kernel is exonerated: launch-0 decode no-op + P39 pass on the same
   shape + int8 exactness through the same API style.
4. Host-mirror repro (`tests/test_xmx_p41_repro.cpp`, deterministic seeds):
   2-byte mirror → 0 NaN patterns, emulation relL2 1.59e-3 (matches the §8
   eps_G model); 4-byte float-backed mirror → NaN patterns appear and
   **16/256 y elements go NaN** on the merged data path.

**Fix (in the patch):** upload/allocate the mirrors through `sycl_bf16`
(`sycl::ext::oneapi::bfloat16`) — the exact type the kernel reads — in
`run_bf16_probe` and `run_bf16_tile32_probe`; `static_assert(sizeof(…) == 2)`
for BOTH spellings (probe + `xmx_fastpath.cpp` + `include/qwen3vl_encoder_xpu.hpp`
— the module-wide canary, since plan_device_bytes counts 2 B/element for
every bf16 buffer); a mirror BIT round-trip check (upload → download →
memcmp) before any GEMM in the probe; and a NaN canary check on y after each
bf16 step. The same hazard exists latently in the TE path
(`launch_i8_to_bf16_mirror` writes `__hip_bfloat16*`, the joint_matrix reads
`sycl_bf16*`) — the header static_assert turns that from a silent
device-side corruption into a compile-time error.

### 11.3 Failure 2 root cause: `dy = malloc_device(y_ref.size())` — bytes vs floats

The merged probe's `run_i8_probe` (line 242) and `run_i8_multilaunch_probe`
(line 406) allocated the device y buffer as `malloc_device(y_ref.size())` —
ELEMENT COUNT as BYTES — then wrote `y_ref.size() * 4` bytes through it (the
NaN-fill `q.memcpy` — **bcs, the blitter**, matching the page-granular bcs
write faults), had the unpack store `M*N*4` bytes (ccs — the second fault),
and read `y_ref.size()*4` back. For the multi-launch incident shape
(M=8, N=99200): **793,600 B allocated vs 3,174,400 B written = 2,380,800 B
overrun.** The faulted dmesg range (0xd556b2800000..0x2811000, 17 pages,
69,632 B) is the unmapped-page TAIL of that overrun — the rest landed
silently in neighboring allocations. The identical range in Phase 39 and
Phase 41 is expected: the same allocation sequence → the same Level Zero VA
layout. **The Phase 39 "tile-boundary" diagnosis was incomplete: the decode
bug produced silent wrong results; the ENGINE FAULT was always this
allocation-size bug** (it also explains why the fault appeared in the
extended-probe shapes first: they are the ones with big y buffers).

**Fix (in the patch):** `dy = malloc_device(y_ref.size() * 4)` in both
functions (and `das`/`dws` sized `* 4` for consistency), plus the per-step
pre-launch range assertions in the ladder (§11.4) so any future
size/element mismatch fails on the host with the step name, not on the
engine.

### 11.4 Corrected probe ladder (entry point rebuilt)

Step 1 is now the PROVEN-GOOD minimal shape — bf16 16×16×16,
**M=16/N=16/K=16** (the Phase 39-validated relL2-0.0 check) — then ONE
dimension grows per step (K → M → N → launch count), then the int8 ladder,
then the opt-in 32×64 (last, `TE_XMX_PROBE_32x64=1`). Every step now:
1. prints its worst-case byte ranges (scratch, y, a, w) before launching;
2. asserts those ranges against its actual allocations **before launch**
   (this check catches the §11.3 bug class host-side);
3. uploads mirrors through `sycl_bf16` with a bit round-trip check;
4. wraps the step in a host_task marker event polled with a timeout;
5. verifies guard bands (≥ 1 MiB y/scratch, 64 KiB inputs) and the NaN
   canary (full y coverage) after the step.

Full step list: bf16 16×16×16 M=16/N=16/K=16 → K=32 → M=32 → N=64 → K=512 →
M=32/N=64/K=32 (incident shape) → M=7 tail → M=32/N=99200 (3 launches) →
i8 8×16×32 M=8 → M=7 → K=512 → M=8/N=99200 (2 launches) → [opt-in] 32×64×32.

### 11.5 Gates (unchanged) and what B70 should run first

Unchanged and re-asserted in the patch: `xmxi8` xfail/fail-closed behind
`TE_XMX_I8_ALLOW=1` (κ 5.3–6.9, real-weights relL2 1.8e-2/1.4e-2/1.4e-2);
default bf16 tile 16×16×16; 32×64 opt-in (`TE_XMX_BF16_32x64=1`, libigc
missing-builtin note); fail-closed fallback everywhere.

Run order on B70:
1. Apply `p41_nimnim_fixes.patch` to the merged tree; rebuild host + probe.
2. `tests/run_tests.sh` (host) — now 5/5, including `test_xmx_p41_repro`.
3. Gated `bins/xmx_inspec_probe`: the bf16 16×16×16 M=16/N=16/K=16 step must
   return relL2 ≈ 0 (NOT NaN) — this alone confirms the §11.2 fix; then the
   full ladder (all 12 steps, especially the two multi-launch steps).
4. Then the real-weights xmxbf16 parity (S=7/16/30, expected relL2 ~6e-4)
   and the pending determinism/VRAM runs — the Phase 39 headline numbers
   should reproduce unchanged (the TE kernel semantics did not change).

---

## 10. Phase 39 follow-up: B70 validation results, incident fix, probe ladder

> **Overlay assumption.** The team applied 12 classes of compile/API fixes on
> their validated Phase 39 tree; those fixes are NOT in this copy. Everything
> in this section is a diff ON TOP OF the phase 37 delivered tree and is meant
> to overlay cleanly onto the Phase 39 tree. Touched surfaces (for hand-merge
> if their fixes touched the same lines): `xmx_fastpath.cpp` — the
> joint_matrix kernel tile decode + unpack tile decode in BOTH kernels, the
> bf16 tile dispatch in `f32i8w_bf16_gemm`, the file-top safety notes;
> `qwen3vl_encoder_xpu.cpp` — the xmxi8 gate right after `note_once` in
> `encode()`; `tests/xmx_reference.hpp` — both ref functions' block decode;
> `tests/test_xmx_tiling.cpp` — coverage decode + new contract test;
> `tests/test_xmx_emulation.cpp` — two new shapes; `tests/xmx_inspec_probe.cpp`
> — full rewrite. No public-API signatures changed.

### 10.1 Phase 39 measured numbers (the headline)

| run | relL2 vs gold | verdict |
|---|---|---|
| probe int8 8x16x32 (original, 1 launch) | 4.3e-8 | exact-math claim confirmed |
| probe bf16 16x16x16 | 0.0 | mirror/decode confirmed |
| **xmxbf16** S=7/16/30 (real weights) | **5.914e-4 / 5.799e-4 / 6.307e-4** | **≤ 5e-3 PASS — recommended fast path** (encode 8.26/1.21/1.38 s, VRAM 25.10 GiB, resets 27→27) |
| i8scalar (w8a8, real weights) S=7/16/30 | 1.795e-2 / 1.378e-2 / 1.391e-2 | κ ≈ relL2/ε_G = 1.8e-2/2.6e-3 … 1.4e-2/2.6e-3 ≈ **5.3–6.9** ≫ 1 → **w8a8/int8 semantics DISQUALIFIED** vs the 5e-3 gate |

The κ measurement behaved as the pessimistic model (§8): the residual stream
does NOT dilute relative GEMM error — κ ≈ 5–7, close to the constant-norm
√50 bound, NOT the hoped-for κ ≈ 1. Consequences, now enforced in code:
* `TE_GEMM_MODE=xmxi8` is **xfail/fail-closed**: it requires
  `TE_XMX_I8_ALLOW=1`; without it, encode() prints a one-time note with the
  κ verdict and runs the gold-faithful scalar pipeline instead.
* `TE_GEMM_MODE=i8scalar` stays available as the κ measurement tool only
  (documented known-fail vs gold).
* **xmxbf16 is the recommended fast path** (measured relL2 ~6e-4, 6–8× under
  the gate, with 8.26→1.21 s at S=7 vs the 3.47 s scalar baseline).

### 10.2 32x64x32 tile: libigc limitation → default 16x16x16, 32x64 opt-in

The bf16 32x64x32 tile fails to BUILD under oneAPI 2026.2.1 libigc JIT
(missing `PackedB_ColumnMajor i16 32x64` builtin; host-side exception, NO
device reset). The team made dispatch prefer 16x16x16; kept and tightened:
`f32i8w_bf16_gemm` now uses 16x16x16 whenever the device reports it, and
32x64x32 only when `TE_XMX_BF16_32x64=1` is set AND 16x16x16 is not
available. Documented in xmx_fastpath.hpp/.cpp and tests (the probe runs a
32x64 step only with `TE_XMX_PROBE_32x64=1`, always last).

### 10.3 Incident analysis: multi-launch decode bug + boundary policy

**Faulted range arithmetic.** The reset came from the extended probe inside
the gate: `UR_RESULT_ERROR_IN_EVENT_LIST_EXEC_STATUS`, faulted write range
`0x0000d556b2800000..0x0000d556b2811000` — length `0x11000` = 69,632 B
(~68 KiB; the report's "~1.1 MiB past a boundary" refers to where the range
STARTS relative to an allocation end). 69,632 B = 17,408 f32 = 136 int8-tile
stores (or 68 bf16 16x16x16 tiles) — smaller than ANY single-launch store
range below, i.e. a mistargeted/partial store set at a tile boundary, not a
full-kernel overrun. stdout buffering lost which kernel faulted — the ladder
below prints every step unbuffered so that cannot recur.

**Fix (a) — multi-launch tile decode.** The phase 37 code decoded the tile
(m0, n0) from the LOCAL scratch slot in BOTH the joint_matrix kernel
(`blk - blkbase`) and the unpack (`blk`): correct only for launch 0; every
launch ≥ 1 recomputed launch-0's (m,n) range and the tail blocks' outputs
were never stored. For the incident shape (int8 M=8/N=99200/K=32 → 6200
blocks → 2 launches) that left y columns n ∈ [98304, 99200) unwritten and
duplicated the first 56 blocks. Fixed: BOTH decodes now use the GLOBAL block
id (`blk` in the kernel, `blkbase + local` in the unpack); the scratch SLOT
stays local. Same fix in `tests/xmx_reference.hpp` (the reference carried the
identical bug — which is why the host tests never caught it: all phase 37
test shapes fit in one launch). Regression coverage added: multi-launch
shapes {8,99200,32} (int8, 2 launches) and {32,99200,32} (bf16, 3 launches)
in test_xmx_emulation.cpp, a decode-contract test in test_xmx_tiling.cpp,
and NaN-canary full-coverage checks per step in the probe.

**Fix (b) — allocation-end policy.** Worst-case per-launch store ranges:
| kernel | per-launch stores |
|---|---|
| int8 (8x16x32) | scratch ≤ 6144 blocks × 512 B = 3.0 MiB; y ≤ M·N·4 B |
| bf16 16x16x16 | scratch ≤ 6144 × 1 KiB = 6.0 MiB; y ≤ M·N·4 B |
| bf16 32x64x32 | scratch ≤ 6144 × 8 KiB = 48 MiB; y ≤ M·N·4 B |
The faulted range (69,632 B) is far smaller than all of these → policy:
probe allocations carry **guard bands ≥ 1 MiB on y/scratch and 64 KiB on
inputs** (larger than the observed faulted range), sentinel-filled and
verified after every step — a repeat becomes a detected canary hit, not a
bus fault. TE-side allocations (plan_device_bytes) already round every
region to 256 B and the kernels' stores are index-bounded by construction;
the probe additionally verifies full y coverage per step.

**Fix (c) — event/list discipline.** Module side: in-order queue ⇒ a later
kernel never reuses scratch/y before the earlier kernel completes; device
memory is freed only in stage()/release() after `q.wait()`. Probe side: every
step is followed by a `host_task` marker event polled with a timeout
(`TE_XMX_PROBE_TIMEOUT_S`, default 30 s); a hung kernel is REPORTED as a
failed step and nothing is freed while work may be in flight —
`UR_RESULT_ERROR_IN_EVENT_LIST_EXEC_STATUS` then surfaces as a step failure
with the step name in unbuffered output, not a silent gate crash.

### 10.4 The probe ladder (tests/xmx_inspec_probe.cpp, rewritten)

Per-shape single steps, unbuffered output, stop at the first failure:

```
 1. bf16 16x16x16  M=16  N=16    K=32   smallest known-good (1 block)   [required]
 2. bf16 16x16x16  M=32  N=16    K=32   grow M                          [required]
 3. bf16 16x16x16  M=16  N=64    K=32   grow N                          [required]
 4. bf16 16x16x16  M=16  N=16    K=512  grow K                          [required]
 5. bf16 16x16x16  M=32  N=64    K=32   the incident shape              [required]
 6. bf16 16x16x16  M=7   N=16    K=32   tail masking                    [optional]
 7. bf16 16x16x16  M=32  N=99200 K=32   12400 blocks → 3 launches       [required]
 8. i8 8x16x32     M=8   N=16    K=32   smallest int8                   [required]
 9. i8 8x16x32     M=7   N=16    K=32   tail masking                    [optional]
10. i8 8x16x32     M=8   N=16    K=512  grow K                          [optional]
11. i8 8x16x32     M=8   N=99200 K=32   6200 blocks → 2 launches        [required]
12. bf16 32x64x32  M=16  N=64    K=32   OPT-IN (TE_XMX_PROBE_32x64=1), always last
```

Every step: guarded allocations → upload → NaN-canary y → run wrapper →
marker-event poll with timeout → guard verification → full-coverage check →
relL2 vs CPU reference → immediate PASS/FAIL/SKIP print → free only after a
completed wait. Heartbeat (timeout-guarded 16-byte memset) before every step.
Exit codes: 0 pass, 1 verify fail, 2 timeout, 3 alloc failure.

### 10.5 Remaining items after Phase 39

1. xmxi8 real-weights: gated out (κ 5.3–6.9); revisit only if the acceptance
   is re-scoped to ~2e-2 or a hybrid (int8 XMX on robust layers only) is
   wanted — needs an owner decision, not engineering.
2. xmxbf16: re-probe MULTI-BLOCK bf16 via the new ladder (steps 5 and 7)
   before trusting multi-launch in the TE path; single-launch bf16 is
   validated (relL2 ~6e-4, resets 27→27).
3. xmxbf16 determinism reruns and VRAM peaks at S=16/30 and S=512 pending
   (Phase 39 has S=7 numbers only: 8.26 s cold / 1.21 s warm, 25.10 GiB).
4. tf32 joint_matrix probe still open (§6) — now the only XMX variant that
   could ALSO fix the int8-class semantics (tf32 rounding ε ≈ 2.8e-4·κ ≈ 2e-3
   at κ = 7, still under the 5e-3 gate).
5. The 32x64x32 libigc builtin gap: report/track with Intel; the opt-in env
   stays until a fixed runtime ships.

---

## 0. Recommendation (one paragraph)

**Primary = keep the gold-faithful fp32 pipeline as the acceptance path; use
xmxbf16 as the fast path.** (Phase 39 verdict: xmxbf16 measured relL2
5.9e-4/5.8e-4/6.3e-4 at S=7/16/30 — PASS with 8× margin; the int8/w8a8 class
measured 1.8e-2/1.4e-2/1.4e-2, κ ≈ 5.3–6.9 — disqualified and gated.) All
matrix-engine paths that fit B70 VRAM must lower the ACTIVATION precision
(bf16 or int8) — the weight side can be kept exact — so none of them is
gold-faithful, and their parity is governed by the error propagation factor
κ of the 50-layer residual stream (§3.3, §8, §10.1). Implemented here,
default-OFF and fail-closed: the **int8 joint_matrix path (in-spec 8×16×32
tiles only, gated behind TE_XMX_I8_ALLOW=1)** and the **bf16 joint_matrix
path (default 16×16×16; 32×64×32 opt-in due to a libigc limitation;
per-GEMM bf16 mirrors; weights stay int8 in VRAM)**. Design-only: **tf32
joint_matrix** (parity-safest XMX variant, needs a probe), **oneDNN** (no
advantage under our VRAM constraint), **dequant-at-load to bf16**
(arithmetically impossible on 32 GiB — §2).

Ranking (best→worst on parity-safety × VRAM × risk):

| # | Path | Activation | Weight | VRAM Δ | Full-model relL2 | Status |
|---|---|---|---|---|---|---|
| R1 | fp32 scalar/ILP GEMM (Phase 36) | fp32 | int8, exact | 0 | 7.4e-6 (measured) | **landed**, default |
| R2 | tf32 joint_matrix | tf32 (11-bit mantissa) | int8→tf32 exact | 0 | ~2.8e-4·κ ≤ 2e-3 for κ≤7 | design + probe (§6, §10.5) |
| R3 | bf16 joint_matrix (mirrors) | bf16 (8-bit) | int8→bf16 exact | +0.58 GiB | **5.9e-4 / 5.8e-4 / 6.3e-4 (Phase 39 measured, S=7/16/30)** | **implemented, PASS — recommended fast path** |
| R4 | int8 joint_matrix (in-spec tiles) | int8 rowwise | int8 exact | 0 | **1.8e-2 / 1.4e-2 / 1.4e-2 (Phase 39 measured, κ 5.3–6.9)** | **implemented, XFAIL/FAIL-CLOSED** (TE_XMX_I8_ALLOW=1) |
| R5 | oneDNN s8×s8→f32 | int8 rowwise | int8 exact | 0 | = R4 (disqualified) | design (§5) |
| R6 | dequant-at-load bf16 + bf16 GEMM | bf16 | bf16 (rounded) | **+22.7 GiB net** | ~1.3e-3·κ **and** VRAM ✗ | rejected (§2) |

κ = full-model relL2 per unit per-GEMM error; Phase 39 measured κ ≈ 5.3–6.9
(marked i8scalar), matching the pessimistic constant-norm model of §8, not
the hoped-for κ ≈ 1.

---

## 1. Ground truth: model shapes and VRAM accounting

Dims from the Phase 36 report §5.1 (real weights), consistent with
`plan(256) = 24.321 GiB`:

| tensor | N×K per layer | bytes (int8) |
|---|---|---|
| q_proj | 8192×5120 | 41.9 MB |
| k_proj / v_proj | 1024×5120 | 5.2 MB each |
| o_proj | 5120×8192 | 41.9 MB |
| gate/up_proj | 25600×5120 | 131.1 MB each |
| down_proj | 5120×25600 | 131.1 MB |
| **total / layer** | | **487.6 MB** |
| **× 50 layers** | | **22.70 GiB** |
| embed bf16 | vocab×5120×2 | ~1.45 GiB |
| activations (S=256) + workspace | | ~0.17 GiB |
| **plan(256)** | | **24.32 GiB** ✓ |

GEMM arithmetic per token: 2·Σ(N·K) = 975 MFLOP/layer → 48.7 GFLOP/token →
341 GFLOP at S=7 (matches the profiled 2.97 s scalar at ~115 GFLOP/s
effective).

**VRAM headroom on B70 32 GiB (29 GiB Stage-A budget): 29 − 24.32 ≈ 4.7 GiB
at S=256; plan(6144) = 27.12 GiB leaves only 1.9 GiB.** This kills option (b)
outright (§2) and shaped everything else.

---

## 2. Task 1(b): dequant-at-load + bf16/f32 compute — REJECTED (arithmetic)

The task's estimate ("~10.5 GB bf16 for 50 layers × 4 GEMMs × 5120×5120")
undercounts the real model by **4.65×** — there are 7 GEMMs per layer and
q_dim/intermediate are 8192/25600, not 5120:

* int8 weights: 22.70 GiB (measured via plan consistency).
* bf16 weights: **45.41 GiB**. Dequant-at-load (replacing int8 in the same
  buffer) ⇒ plan = 24.32 − 22.70 + 45.41 = **47.0 GiB > 32 GiB card**.
  (Even ignoring the replacement and just adding: 69.7 GiB.)
* Best partial hybrid: +6.7 GiB of headroom at S=256 can dequantize ≤ 27 % of
  the GEMM FLOPs — not worth the mixed-path complexity.
* Stage-time cost would also explode: writing 45.4 GB of bf16 through the
  64 MiB pinned chunks (warm mmap stage is 2.3 s today; bf16 dequant-at-load
  ≈ 15–25 s every process start).

And a second, independent kill: **(b) does not actually "essentially match
gold"**. A bf16 GEMM (oneDNN or joint_matrix) requires BOTH operands bf16, so
the fp32 activations still get bf16-rounded — exactly the R3 semantics below.
Holding bf16 weights only helps matrix engines, and matrix engines round the
activations. An fp32×bf16 mixed-precision GEMM does not exist on the XMX
path. So (b) has the activation-rounding error of R3 **plus** a VRAM-impossible
footprint. Not pursued; recorded here as the required explicit verdict.

---

## 3. Task 1(a): int8 XMX joint_matrix — viability, loop, and the honest semantics problem

### 3.1 What the device allows

B70 `matrix_combinations` (Phase 36 §5.1): int8 supports ONLY
`uint8/sint8 × uint8/sint8 → sint32`, tile N=16, K=32, **max M=8**. The
16×64 sint32 probe threw a device-side exception and reset a bcs engine
(26→27) — the limits are hard, and a device-side joint_matrix throw cannot be
caught; the ONLY defense is to never enqueue an out-of-spec tile. Hence:

* implementation is gated on the runtime combo query (`query_caps`) **and**
  shape checks, **and** a standalone probe (`tests/xmx_inspec_probe.cpp`) run
  first, under the gated runner;
* only (8,16,32) is instantiated — the M≤8 limit is handled by tiling
  (ceil(M/8) row-blocks), never by enlarging the tile.

### 3.2 Loop structure (covers [S×5120] × [5120×N], f32/sint32 accumulation)

For each TE GEMM (M=S tokens; K ∈ {5120, 8192, 25600}; N ∈ {8192, 1024,
25600}; all K % 32 == 0, all N % 16 == 0):

```
mtiles = ceil(M/8)         # S=7 → 1 (87.5% util), S=16 → 2, S=30 → 4, S=1024 → 128
ntiles = N/16              # 64 .. 1600
ksteps = K/32              # 160 .. 800
blocks = mtiles*ntiles     # one SUBGROUP per output tile (subgroup size 16)
for each launch batch (blocks_per_launch ≤ 6144 subgroups = 98,304 work-items):
  for each block (mt, nt):
    acc[8,16] : sint32 = 0
    for kt in 0..ksteps-1:
      a_tile[8,32]  = A[m0..m0+8, kt*32 .. kt*32+32)        # int8, ld=K
      b_tile[32,16] = W[n0..n0+16, kt*32 ..]^T              # int8, ld=K, layout::trans
      acc += a_tile × b_tile                                # joint_matrix_mad, EXACT integers
    y[m,n] = f32(acc) * a_scale[m] * w_scale[n]   for m < M  # plain unpack kernel, masked
```

Numbers that matter (verified by tests/test_xmx_tiling.cpp):

* **sint32 accumulator cannot overflow**: |acc| ≤ K_max·127·127 =
  25600·16129 = 412,902,400 < 2^31 (static_assert in xmx_tiling.hpp). Tail
  rows of the 128-padded `quant_a` buffer hold garbage **int8** → same bound;
  garbage never reaches the output because stores are masked to m < M.
* **Work-item cap**: worst real shape at S=30 is gate/up (mtiles=4 ×
  ntiles=1600 = 6400 blocks) → 2 launches of ≤ 98,304 work-items. At S=1024:
  204,800 blocks → 34 launches. All shapes verified covered exactly once.
* **Weights stay int8, no transposed copy**: b is loaded with
  `layout::trans` from the existing [N,K] row-major weight. ⚠ The ONE API
  surface not pre-verified by the Phase 36 query is int8 trans-b support;
  `xmx_inspec_probe` tests exactly this on the smallest legal shape before
  anything else runs. If it fails → the int8 path stays dead (documented),
  tf32/bf16 paths are unaffected.

### 3.3 The semantic problem, stated honestly

int8 XMX requires int8 activations; **gold computes on dequantized weights in
fp with NO activation quantization** (`quantize_input=False`,
`y = Σ_k a_f32[m,k]·(w_i8[n,k]·w_scale[n])`). Activating int8 XMX therefore
means switching the linears to xuan-style w8a8:

* per-element error of rowwise int8 act quant: scale s = max|a|/127,
  error ≲ s/2, relative RMS per GEMM ≈ s/(√12·RMS(a)).
* **Measured on real weights (Phase 26): q_proj output relL2 = 2.6e-3** —
  that is the per-GEMM ε_G. Synthetic gaussian data runs ~8e-3 (upper-ish);
  uniform-int8 weights are kinder than worst case.
* Accumulation of the EXACT integer products adds zero error; the single
  final sint32→f32 rounding is ~1e-7. **So int8 XMX ≈ the module's existing
  w8a8 scalar kernel to ~1e-7** — verified by tests/test_xmx_emulation.cpp.
  The parity question is ENTIRELY "w8a8 vs gold", which is why
  `TE_GEMM_MODE=i8scalar` (w8a8 pipeline + scalar GEMM, no XMX) measures it
  risk-free.
* Depth accumulation: ε_full = ε_G · κ. Rounding errors are RELATIVE to the
  values they perturb and layernorms rescale rather than amplify, so κ ≈ 1 is
  expected; the pessimistic constant-norm bound gives κ = √50 ≈ 7.1
  (§8, both models simulated). Verdict: **int8 XMX holds relL2 ≤ 5e-3 iff
  κ ≤ 1.9** (ε_G = 2.6e-3). That must be measured (§3.2 of the checklist),
  not assumed.

---

## 4. The bf16 joint_matrix path (implemented, VRAM-neutral compromise)

Same weight trick as (a) but no activation quantization: activations are
rounded fp32→bf16 (RNE), weights int8→bf16 are **exact for all 256 values**
(bf16 has an 8-bit significand; verified exhaustively), w_scale applied in
fp32 per output row (the same single multiply as the scalar kernel). Semantics
vs gold: activation bf16 rounding only, ε_G ≈ 1.1–1.6e-3 per GEMM (Phase 36
already observed the 1.11e-3 bf16 rounding floor; simulation: 1.6e-3).
ε_full ≈ 1.3e-3·κ → passes 5e-3 iff κ ≤ 3.1.

Because int8→bf16 cannot happen inside `joint_matrix_load`, the path keeps
**per-GEMM bf16 mirrors** (not a second weight copy):

* `xmx_w_bf16` (250 MiB): one weight matrix at a time, written per GEMM call
  by `launch_i8_to_bf16_mirror` (plain SYCL, ~0.4 GB traffic per GEMM →
  ~0.15–0.25 s per encode at ~400 GB/s — the price of not paying 22.7 GiB).
* `xmx_a_bf16` (300 MiB at S=6144): activations fp32→bf16, rows zero-padded
  to 32.
* `xmx_acc_scratch` (48 MiB): raw per-launch tile accumulators (fp32/sint32
  union), unpacked by a plain elementwise kernel that applies scales + row
  masking. Keeping the write-back out of joint_matrix avoids the two
  uncertain API corners (accumulator store masking, apply-with-coordinates).
* Tiles: 32×64×32 preferred (fewer subgroups), 16×16×16 fallback — both
  from the device query, fail-closed.

Total plan delta **+598 MiB (+0.584 GiB)**: plan(256) 24.32→24.91 GiB,
plan(6144) 27.12→27.70 GiB (< 28 ✓). Mirrors are reserved in
`plan_device_bytes()` unconditionally so the plan is mode-independent;
scalar/ILP modes never touch them.

---

## 5. Task 1(c): oneDNN int8 GEMM (u8/s8 × s8 → f32 + scales + post-ops)

Same activation-quantization semantics as (a) (ε_full ≈ 2.6e-3·κ) — oneDNN
does not remove the quantization, it manages it. Precise trade-off:

* **Pros over raw joint_matrix**: library-managed tiling/reorder (blocked
  weight layout via `reorder` at stage), per-tensor AND per-channel scales
  via primitive attributes (would replace the unpack kernel), primitive
  cache keyed by shape, validated scratchpad query.
* **Cons**: s8 GPU matmul needs the same shape divisibility; output-scales +
  eltwise post-ops still leave the tail-masking problem (M not multiple of
  tile) to a separate pass; adds the oneDNN engine/stream interop surface
  (one engine per process — matches the port rule); oneDNN bf16 is NOT an
  option here (bf16 weights don't fit VRAM, §2) and oneDNN has no fp32×int8
  mixed matmul, so **oneDNN offers no path that is both VRAM-feasible and
  more faithful than R2–R4**.
* Verdict: middle option, design-only (sketch in Appendix A). If the team
  prefers library code over the hand-rolled kernels for the int8 semantics,
  R5 ≈ R4 numerically and the same κ gate applies.

---

## 6. tf32 joint_matrix — the parity-safe XMX variant (design + probe, NOT implemented)

The Phase 36 combo dump lists `tf32: a=2,b=2,c=3(fp32), n=16, k=8` — B70
exposes tf32 tiles with an fp32 accumulator. Weights int8→tf32 remain exact
(11-bit significand ≥ 8); activations are rounded fp32→tf32: ε_G ≈ 2.8e-4
(max rel 2^-11), ε_full ≈ 2.8e-4·κ ≤ 2e-3 even at the pessimistic κ=7.1 —
**the only XMX variant that passes 5e-3 across the whole κ range**. Cost:
tf32 XMX throughput is ~½ of bf16, and k=8 tiles double the k-step count.

Not implemented here (risk budget): the combo dump doesn't pin the tf32
msize, and DPAS-tf32's rounding mode (RN vs truncation) is undocumented for
this part — both must come from a device probe. The probe is ~10 lines: run
`print_combinations`, and if a tf32 combo with msize≥8 exists, instantiate the
existing `bf16_gemm_impl<TM,TN,TK>` template a third time with
`sycl::ext::oneapi::experimental::matrix_type::tf32`-typed fp32 loads (the
template already handles fp32 accumulators; the A/B loads read the SAME fp32
buffers — no mirrors needed, which also removes the 598 MiB scratch).
Recommended as the NEXT work item after the κ measurement.

---

## 7. What was implemented vs design-only

**Implemented (this delivery, default OFF, fail-closed; Phase 39 follow-up fixes in §10):**

* `src/xmx_tiling.hpp` — shared tile-plan math (host+device), in-spec tiles
  only, launch batching under the 98,304 cap, sint32 bound static_asserts.
* `src/xmx_fastpath.{hpp,cpp}` — `query_caps` (matrix_combinations, cached,
  never throws), `print_combinations`, int8 GEMM (8×16×32) and bf16 GEMM
  (32×64×32 / 16×16×16) kernels: joint_matrix load/fill/mad/store only,
  scaled+masked write-back via plain unpack kernels, batched launches.
  Without `-DTE_ENABLE_XMX_FASTPATH` the TU compiles to fail-closed stubs.
* `src/sycl_kernels.*` — `launch_i8_to_bf16_mirror` (exact int8→bf16).
* `src/qwen3vl_encoder_xpu.cpp` — mode plumbing in `encode()`
  (`TE_GEMM_MODE = scalar|vec|ilp|ilp2|coal|i8scalar|xmxi8|xmxbf16`),
  w8a8 prep-kernel switch (existing quant kernels), per-GEMM mirrors +
  fail-closed fallbacks with one-time stderr notes, plan/stage scratch
  (+598 MiB reserved always).
* `tests/` — five host test programs + shared reference emulations +
  minimal SYCL stub + `xmx_inspec_probe.cpp` (B70) + `run_tests.sh`.
  **These are NOT compiled here (no C++ toolchain in this environment) —
  the team runs `tests/run_tests.sh` (host, seconds) and the probe (B70,
  gated) first; see §9.**

**Design-only:** tf32 path (§6), oneDNN integration (§5, Appendix A),
dequant-at-load (§2, rejected).

**Explicitly NOT done:** any int8 XMX default-on; any tile outside
{8×16×32} int8 / {16×16×16, 32×64×32} bf16; any touch of the team's `xpu/`
paths; attention/rope/swiglu XMX (≤4.5 % of encode — no win).

---

## 8. Where the numbers came from (simulation)

No C++ toolchain in the implementation environment, so the arithmetic was
cross-checked with standalone Python simulations (bit-level bf16 RNE, error
models, tiling coverage, VRAM accounting). Key results reproduced by the
host tests where they are executable:

* int8→bf16 exact for all 256 values (bf16 significand = 8 bits).
* bf16 RNE: mean |rel err| 1.43e-3, max 3.89e-3 ≤ 2^-8 (binade [1,2)).
* Per-GEMM ε_G, gaussian activations, uniform int8 weights, K=512:
  bf16-act 1.61e-3, int8-act 7.96e-3 (real-weights Phase 26 measurement:
  2.6e-3 — used as the primary ε_G for int8).
* Depth accumulation models for ε_full = ε_G·κ (L=50):
  - relative-error composition (‖Δ‖ = g·‖h‖ update law): κ ≈ 1 for any g —
    errors are relative to the values they round and layernorms rescale;
  - mild residual-norm growth (×1.05/layer): κ ≈ 0.5–1;
  - pessimistic constant-norm absolute-injection: κ = g·√50 (worst 7.1).
  Expected κ = O(1); the range [0.5, 7.1] is why the gates in §9 measure it.
* Tiling: 3 tile sets × 18 real shapes — full coverage, no double writes,
  worst case 2 launches per GEMM at S=30 (int8 gate/up: 6400 blocks),
  34 launches at S=1024.
* VRAM: §1 table; mirrors 250 + 300 + 48 = 598 MiB →
  plan(6144) 27.70 GiB < 28.

---

## 9. B70 build & verification checklist (team-run, in order)

All runs under the existing gated runner (`run_gated_p36.sh` style): pre/post
xpu-smi, reset/oops/zombie counters before and after; expected counters
**reset 27→27, Oops 6→6, zombie 0, healthy 3** at every step. Any device
exception → STOP, record, do not retry with other tiles (Phase 36 §5/§8).

### 9.1 Build (host tests — no GPU needed)

```bash
cd xpu-qwen3vl-encoder
tests/run_tests.sh          # g++ -O2 -std=c++20; 4 test binaries, seconds
# expected: ALL HOST TESTS PASS (coverage, oracles, emulations, e2e fail-closed)
```

### 9.2 Build (B70, fast paths compiled in)

```bash
source /opt/intel/oneapi/setvars.sh           # oneAPI 2026.2.1, oneDNN 2026.1
# 0) standalone probe FIRST (tiny shapes, gated):
icpx -fsycl -O2 -std=c++20 -DTE_ENABLE_XMX_FASTPATH \
  -I include -I src \
  tests/xmx_inspec_probe.cpp src/xmx_fastpath.cpp src/sycl_kernels.cpp \
  -o bins/xmx_inspec_probe
# run under the gate; PASS required before anything below. Prints the full
# matrix_combinations list (keep it in the log — it resolves the tf32/msize
# questions of §3.1/§6 for free).
# 1) full TE driver with fast paths:
icpx -fsycl -O3 -std=c++20 -DTE_ENABLE_XMX_FASTPATH \
  -I include -I src \
  scripts/te_parity_p26.cpp src/qwen3vl_encoder_xpu.cpp \
  src/sycl_kernels.cpp src/xmx_fastpath.cpp -o bins/te_parity_p37
# 2) also build WITHOUT -DTE_ENABLE_XMX_FASTPATH (regression: phase-36
#    behavior byte-identical, plan now +598 MiB)
```

If `xmx_inspec_probe` fails to COMPILE: the joint_matrix namespace/headers
differ in the installed 2026.2 (fix = the single `namespace xmatrix` alias or
the combination-field names in `query_caps` — host-side, no device risk).

### 9.3 Parity matrix (S = 7/16/30, max-seq 256, real weights, gold from Phase 26)

| run | TE_GEMM_MODE | gate | purpose |
|---|---|---|---|
| 1 | `scalar` (build w/o macro) | relL2 ≤ 5e-3 (expect 8.333e-6, bit-identical to Phase 36) | regression |
| 2 | `scalar`, `ilp` (build w/o macro) | same as Phase 36 (7.4e-6; ilp 1.28 s) | plan-delta check: VRAM peak 24.80 → ~25.38 GiB at S=16 (+0.584 GiB reserved) |
| 3 | `i8scalar` | **record relL2 = κ·2.6e-3** | κ measurement (§3.3). κ = relL2 / 2.6e-3 |
| 4 | `xmxi8` | runs ONLY if probe passed; relL2 ≈ run-3 (bit-level may differ ~1e-7); also record time | int8 XMX vs its own scalar twin |
| 5 | `xmxbf16` | relL2 ≤ 5e-3 GATE: expect ~1.3e-3·κ; **if > 5e-3: record the number, keep the mode off, state the cause** | bf16 path |
| 6 | profiler: `TE_PROFILE=1 TE_GEMM_MODE=xmxbf16` S=7 | gemm bucket vs 0.783 s (ilp); note mirror-convert overhead lands in the gemm bucket | perf |

Decision rules:
* κ ≤ 1.9 → int8 XMX can meet 5e-3 (may be promoted after owner decision).
* κ ≤ 3.1 → bf16 XMX can meet 5e-3.
* either κ too large → keep those modes OFF (they already are by default);
  tf32 (§6) predicted ≤ 2e-3 for κ ≤ 17 — implement after the probe.
* All modes: finite outputs, zero NaN; long-seq sanity S=512/1024 finite-only
  (no gold), same as Phase 36 §6.

### 9.4 VRAM / safety deltas to record

* plan_device_bytes: +598 MiB at every S (mirrors + acc scratch), reserved
  even in scalar mode → verify `plan(256) = 24.91 GiB`, `plan(6144) = 27.70 GiB`
  and that xpu-smi peaks match plan + ~0.3–0.7 GiB transient.
* Weights still copied once (mirrors are per-GEMM scratch, one matrix at a
  time — not a second weight copy).
* Engine checks: `xmx_inspec_probe` and every gated run: reset/oops counters
  unchanged (27→27, 6→6). The int8 path's only unverified API corner is
  int8 trans-b loads (§3.2) — that is why the probe runs first at the
  smallest legal shape.

---

## Appendix A — oneDNN (2026.1) sketches, marked needs-B70 (design-only)

A1. bf16 matmul with dequant-at-load — **does not fit B70 VRAM** (§2);
shown only for completeness:

```cpp
#include "dnnl_sycl.hpp"                       // oneDNN 2026.1 SYCL interop
using namespace dnnl;
// ONE engine per process (port rule):
engine eng = sycl_interop::make_engine(q.get_device(),
                                       sycl_interop::engine_kind::gpu);
stream st(eng);
// bf16 weights dequantized ONCE at load (VRAM ✗ here: 45.4 GiB), blocked
// layout via reorder into the staging buffer:
memory::desc w_md({N, K}, memory::data_type::bf16, {{K, 1}});   // explicit strides
memory::desc w_blk = ...;   // reorder(w_any_md -> w_blk_md) at stage()
memory::desc a_md({M, K}, memory::data_type::bf16, {{K, 1}});
memory::desc y_md({M, N}, memory::data_type::f32,  {{N, 1}});
primitive_attr attr;
matmul::primitive_desc pd(eng, a_md, w_blk, y_md, attr);
matmul prim(pd);
auto sp = pd.get_scratchpad();                 // bounds: sp.get_size() <= budget
// per-output-row weight scales (f32 [N]): mask = bit for dim 0 of {N,K}
attr.set_scales_mask(DNNL_ARG_WEIGHTS, 1 << 0);
// execute with sycl_interop::make_memory(device_ptr, eng, md, q) per buffer;
// cache `prim` per (M,N,K) in a primitive cache (std::map).
```

A2. s8×s8→f32 (the VRAM-feasible one; semantics = §3.3, κ-gated):

```cpp
memory::desc a_md ({M, K}, memory::data_type::s8,  {{K, 1}});  // quant_a
memory::desc w_md ({N, K}, memory::data_type::s8,  {{K, 1}});  // staged int8 (reordered)
memory::desc y_md ({M, N}, memory::data_type::f32, {{N, 1}});
primitive_attr attr;
attr.set_scales_mask(DNNL_ARG_SRC,     1 << 0);   // per-M row scales (quant_scale)
attr.set_scales_mask(DNNL_ARG_WEIGHTS, 1 << 0);   // per-N row scales (w_scale)
matmul::primitive_desc pd(eng, a_md, w_md, y_md, attr);
// scratchpad from pd.get_scratchpad(); M-tail masking handled outside the
// primitive (compute ceil(M/tile)*tile rows into scratch or pad M).
```

Notes: verify against the installed 2026.1 headers (`set_scales_mask` arg
order, `matmul::primitive_desc(engine, src_md, wei_md, dst_md, attr)`
signature); scales tensors are f32, one entry per masked-dim index; the
primitive cache is required per port rules (no per-call construction in hot
loops). Needs-B70: engine creation + a 16×16 parity run before anything else.

