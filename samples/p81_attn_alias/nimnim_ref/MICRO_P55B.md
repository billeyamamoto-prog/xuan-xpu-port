# MICRO_P55B — MICRO=3 VRAM fix: staging aliasing + chunk sizing (Phase 55b, Roadmap M1.3)

Author: NIMNIM (worker, task_dbbce7f97a58) · 2026-12-25 · Apache-2.0 · static
work only (no B70/DPC++ here; nothing committed). Ground truth:
`ref-m13/XPU_PORT_PHASE74.md` (1-step A/B: micro0 26,092 / micro1 25,216 /
micro2 25,997 / micro3 25,066 ms; VRAM 23,795 / 24,114 / 24,975 / 25,812 MiB),
`XPU_PORT_PHASE75.md` (8-step: old 26,069.7 vs micro3 25,068.9 ms/step =
−1,000.8; bit-identical latents byte-for-byte; VRAM 24,318 vs 26,022 peak,
p10_mem ws 2,808.2 vs 4,852.3 MiB), `ref-dit-attn/p10_long_dit.cpp` (flow),
and my `MICRO_P55.md` (the staging design).

Deliverables: `patches/p11_attn_micro_alias_p10.patch` (stackable; also applies
to the team's adapted no-flash tree — verified both), `src/p11_attn_micro.*`
(alias + chunk-override helpers), `tests/test_attn_micro_alias_py.py`
(executed here, 8/8 PASS — `RESULTS_MICRO_ALIAS_PYTEST.md`).

---

## Task 1 — staging accounting + the aliasing proof

### 1.1 Where the +1,704 MiB actually comes from (premise correction)

The task's premise calls the whole +1,704 MiB peak delta "the staging buffer".
The workspace accounting splits it into TWO parts (model vs measured, p75):

| component | size formula | @chunk 8192 | @chunk 16384 |
|---|---|---|---|
| **staging (bit 1)**: `kvc [R, 2·INNER]` + `qc [R, INNER]` bf16 | 3·R·INNER·2 B | **336 MiB** | **672 MiB** |
| **chunk growth (bit 2)**: qkv/attn/fc1/delta/qi8/qf/of/qscale scale with R | Σ — | (baseline) | **+1,372 MiB** |
| model total ws delta | | 0 (micro=0) | **+2,044 MiB** — matches the measured p10_mem delta **+2,044.1 MiB** exactly |
| measured VRAM **peak** delta | | — | **+1,704 MiB** (the old run's peak already carries a ~710 MiB transient above its 23,608 flat; micro3's flat is 25,626 = +2,018) |

So: **the staging buffer proper is 336/672 MiB (8192/16384), and the chunk-16384
growth is 1,372 MiB.** (My P55 doc quoted 352/705 in MB — same numbers, unit
convention; the model now reproduces the measured ws delta to 0.1 MiB — host
test t5c.) Any fix must therefore address BOTH parts to reach the option-(a)
bar (increment ≤ 0–200 MiB).

### 1.2 Persistent or churn?

**Persistent.** All p10 workspace buffers are allocated once in `p10_ws_alloc`
(at `p10_reset`) and freed at `p10_close`/re-reset; nothing is per-run/per-stage
churn, and there is no allocator pool to alias against at runtime. The peak
"spikes" (25,720→26,022) are per-step allocator transients on top of the flat
25,626, not separate allocations (p75 §3.3: no step-over-step growth → no
leak). Consequently the only way to remove the staging cost is to **not
allocate it separately at all** — i.e. alias it onto an existing buffer whose
live windows are disjoint.

### 1.3 Aliasing onto the MLP scratchpad — SOUND (proof)

Target: `w.fc1 = [R, 2·FFN] = [R, 28,672] bf16` = **4 units** of [R, INNER].
Staging needs `kvc` = 2 units + `qc` = 1 unit = **3 units ≤ 4** — fits for
EVERY chunk R (4096/8192/16384 all verified; one unit spare), because
FFN = 2·INNER exactly.

**Lifetime disjointness proof** (single in-order queue ⇒ submission order =
execution order; evidence = grep of `p10_long_dit.cpp`: `w.fc1` appears only
at alloc (262), required-ok checks (271/276), the fc1 GEMM write (408), the
swiglu read (409), and free (287) — no other toucher; the debug dumps read
x/qkv/attn only; `p10_final_layer` allocates its own buffers; `p10_attn_bench`
touches neither):

Per block L, in submission order:
1. **KV pass** (chunks 1..C): `kvc` written (GEMM) → read (expand_kv). fc1 untouched.
2. **Q pass** (chunks 1..C): `qc` written (GEMM) → read (expand_q, the LAST
   kvc/qc touch of the block). fc1 untouched.
3. **MLP pass** (chunks 1..C): fc1 written (fc1 GEMM, first chunk) → read
   (swiglu, last chunk). kvc/qc untouched.

Therefore: last read of kvc/qc in block L **strictly precedes** first write of
fc1 in block L; last read of fc1 in block L **strictly precedes** first write
of kvc in block L+1 (the next block's KV pass submits after this block's MLP
pass). No overlap exists in any execution interleaving the in-order queue can
produce. Edge cases checked: `P10_STOP_AFTER=kv|attn` (MLP never runs — alias
trivially safe), debug dumps (no fc1 reads), final layer (own buffers),
`p10_attn_bench` (no workspace staging). The host mirror asserts all of this
interval-wise, including negative controls (t6/t6n/t7n: an in-window fc1 write
WOULD corrupt aliased qc but not separate qc — the checker detects it).

**What breaks if a lifetime DID overlap**: the MLP fc1 GEMM would overwrite
`qc` (garbage Q columns → wrong attention → wrong latents) or a stale `kvc`
read would feed rope/gather (wrong K/V). Because the corruption is silent
(bit-differing output, no crash), the B70 gate is the latents bit-identity +
`P10_DUMP_QKVROPE` Q-column bit-compare — same gates that validated bit 1.

### 1.4 The chunk half

bit 2 (chunk 16,384) buys **~0.15 s/step** (p74 1-step: micro1 25,216 vs
micro3 25,066; micro2 alone −95 ms ≈ noise) and costs **+1,372 MiB**. With the
alias removing the staging increment, the remaining peak delta is the chunk
growth — so the ≤ 200 MiB-increment bar and the ≤ 25.0 GiB roadmap bar are
both met cleanly by running the column skip at **chunk 8192** (speed loss
~0.10–0.15 s/step vs micro=3, recovering the full 1,372 MiB). chunk 4096
would recover a further ~700 MiB but halves the sidecar call size for no
additional need — not recommended. Chunk invariance is bit-identical
(Phase 11 measured 4096 vs 8192; p74/p75 re-confirmed 8192-vs-16384 latents
bit-identical through the micro path).

---

## Task 2 — implemented toggles + patch

**Patch**: `patches/p11_attn_micro_alias_p10.patch` — stackable on
`p11_attn_micro_p10.patch` (applied to the original Phase-11 tree, base
`8d38ce55…`); the post-micro state it diffs from is md5
`p10_long_dit.cpp 504f0c0e…` / `p10_build.py 7cba50bd…` / `build_p10.sh
0f209d9d…` — the last two **identical to the team's p74 adapted-tree files**,
and the patch was **also verified to apply cleanly on the adapted no-flash
`p10_long_dit.cpp 4bb0b243…`** (procedure in the patch header). No
build-script changes (the micro TU is already compiled).

**New runtime toggles** (read per call, like all P10_*/P11_* knobs):

| toggle | default | effect |
|---|---|---|
| `P11_ATTN_MICRO_ALIAS` | **1** | when bit 1 is active, kvc/qc alias fc1 (0 extra VRAM). `=0` restores the Phase-55 separate allocation (+336/672 MiB). Output-neutral by construction; inert at MICRO=0. |
| `P11_ATTN_MICRO_CHUNK` | unset | explicit chunk rows for the micro default path (wins over bit 2; only when micro flags active AND the caller passed `--chunk 0`). `P11_ATTN_MICRO=1 + P11_ATTN_MICRO_CHUNK=8192` = column skip at the old chunk size. |

Implementation: `w.kvc = w.fc1; w.qc = w.fc1 + R·2·INNER; w.kvc_aliased = true`
in `p10_ws_alloc` (alias branch, fail-closed: falls back to separate
allocation if `fc1` is somehow absent); `p10_ws_free` skips freeing aliased
views (`w.kvc_aliased` guard — no double-free); `micro_alias()` /
`micro_chunk_override()` in `p11_attn_micro.{hpp,cpp}` (core-host code only);
the one-time qkv memset and all micro GEMM/scatter logic unchanged. **No
default is flipped**: `P11_ATTN_MICRO=0` byte-identical; MICRO=1/3 outputs
bit-identical (alias moves a base address, never a value).

**Host checks** (`tests/test_attn_micro_alias_py.py`, executed, 8/8 PASS):
allocation accounting (t5a capacity 3≤4 units ∀R; t5b delta formulas; t5c
model vs the measured p75 ws delta, 0.1 MiB agreement), lifetime
disjointness interval model over chunk {4096,8192,16384} × stop_stage {0,1,2}
(t6) with negative controls (t6n, t7n), alias value-neutrality end-to-end
block model (t7), chunk-override semantics (t8). Existing suites still pass
(4/4 micro, 9/9 flash).

---

## Task 3 — B70 safe verification steps (one run per stage, stop-on-anomaly)

Build: apply `p11_attn_micro_p10.patch` (if absent) + `p11_attn_micro_alias_p10.patch`
on the p74/p75 tree (or the adapted-tree procedure in the patch header), re-run
`tests/test_attn_micro_alias_py.py` (host), rebuild `libp10dit.so`.

| stage | run (p75_run_cell.sh conventions; single process/queue/handle; timeout INT + 45 s grace; 2 s VRAM sampler; gate before/after) | env | expected forward | expected VRAM peak | parity gate |
|---|---|---|---|---|---|
| B0 | 1-step smoke, tiny-S (p74 `p74_smoke.py` style) | `P11_ATTN_MICRO=1` (alias on) | rc=0 | — | outputs bit-identical to micro=0/3 smoke |
| B1 | 1-step A/B ×3 runs: micro=0 anchor; **micro=1+alias** (`P11_ATTN_MICRO=1`, chunk 8192); **micro=3+alias** (`P11_ATTN_MICRO=3`) | as listed | ≈ 26,092 / **≈ 25,216** / **≈ 25,066** ms | ≈ 23,795 / **≈ 23,8xx** / **≈ 25,1xx** MiB (25,812 − 672) | latents **bit-identical** (relL2 0.0, sha256 equal) for all three; `P10_DUMP_QKVROPE` Q columns bit-compare 0 diff |
| B2 | 8-step full cell ×2: micro=0 anchor (reuse p75 old_res8 as the anchor if the lib is unchanged — else rerun); **micro=1+alias** | | **≈ 25.2 s/step** (−0.85 vs 26,070) | **≈ 24,32x MiB** (≤ 25.0 GiB ✓, ~4.3 GiB headroom) | latents bit-identical vs the micro=0 anchor |
| B3 (optional) | 8-step **micro=3+alias** (chunk 16384) | `P11_ATTN_MICRO=3` | ≈ 25.07 s/step (unchanged by alias) | **≈ 25,3xx MiB** (26,022 − 672; ≤ 25.0 GiB ✓ with ~0.28 GiB margin) | bit-identical |

Gates every stage: resets 0→0, Oops 0→0, oom 0→0, zombies 0→0, owner healthy,
VRAM < 28 GiB, host avail > 27 GiB, rc=0; any anomaly → stop, keep the mon.log,
no retry. Failure diagnosis: if B1 latents differ ONLY under alias → the
disjointness proof is violated on-device (stop; `P11_ATTN_MICRO_ALIAS=0` is the
safe fallback and the diff localizes it).

**Formal default recommendation** (after B1+B2 gates pass):
- Safest: **`P11_ATTN_MICRO=1`** (alias default-on, chunk 8192) — VRAM peak
  ≈ MICRO=0 (increment ≈ 0–30 MiB, meets the ≤ 200 MiB bar), −0.85 s/step.
- Max speed: **`P11_ATTN_MICRO=3`** (alias on) — −1.0 s/step at ~25.3 GiB peak,
  which also satisfies the roadmap's ≤ 25.0 GiB bar (25,317 < 25,600 MiB) with
  ~0.28 GiB margin — thinner; owner's call. The flip itself is a runner-env
  line (`P11_ATTN_MICRO=1` in `p75_run_cell.sh`/production launcher), not a
  lib change; `P11_ATTN_MICRO=0` remains available and bit-identical either way.
