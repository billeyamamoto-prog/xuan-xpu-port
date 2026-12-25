# xpu/phase87/patches — Phase 87 (item 370, Roadmap M1.4): NIMNIM streaming chunked mux

**Applied on a B70 copy only** (`/tmp/xuan-xpu-p87`, derived from `/tmp/xuan-xpu-p85`); the worktree
`xpu/phase11/p11_run.py` (md5 5e63083b…) is unchanged; owner vendor/venv (`/home/imbelliz/h3-intel/…`),
bot-2/NIMNIM originals read-only; nothing committed. The toggle is **env-gated, default OFF**
(`P11_VAE_STREAM_MUX=1`); unset env = p85 validated path unchanged. No weight-copy cache was added
(see `P87-WEIGHT-CACHE-DESIGN.md` — not carried; no owner-venv change).

## Files (from NIMNIM `p87-stream-mux/patches/`, copied verbatim except the one-line P87.1 fix)

| file | md5 | what |
|---|---|---|
| `p87_p11_stream_mux_patcher.py` | **ed51763953eae8c58a66bf74be212336** (NIMNIM original: 1d32d23a…; +1 line fix, see below) | literal-replacement patcher for the tree's `work/xpu/phase11/p11_run.py`; md5 gate (base must be 3b70db94… = p85 tree runner, fail-closed); 6 context-asserted edits (`--check` dry-run). Applies `P11_VAE_STREAM_MUX` toggle, pre-decode setup (`decode_output_shape`, `av` import, queues, `_on_chunk_finalize`, `_mux_legacy_whole`, `_stream_mux_job`), post-decode fr branch, artifacts (numpy or torch fr), streaming handoff mux, fail-closed fallback. |
| `p87_p11_stream_mux.patch` | 917943dffcee84f47ef5fd07dfe1827f | NIMNIM review diff (base p85 runner md5 3b70db94…); **contains the same missing-binding bug** (see §P87.1 fix) — kept as the NIMNIM draft. |
| `p87_vendor_on_chunk_patcher.py` | 0f5f531ae0c28fb019da434a4f48fcd1 | literal patcher for the tree's **vendor snapshot copy** `vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py` (md5 46834758… = owner value; context-asserted, fail-closed). 6 edits: `decode_temporal`/`decode` gain optional `on_chunk_finalize=None`; `write_part` hook after the chunk XPU→CPU copy; noncausal / still branches raise `NotImplementedError` if a callback is supplied; `decode` forwards. |
| `p87_vendor_on_chunk.patch` | 2a391879bcb4ed31d59b76c859e15182 | NIMNIM review diff for the vendor hook (vs public master). |
| `P87-WEIGHT-CACHE-DESIGN.md` | 0fb2e614ddd21999c13f4f4a8a3db3bf | Task-2 design (weight-copy cache inside the owner venv eager int8_linear — NOT implementable from the vendor tree; recommendation: do not carry). |
| `p87_p11_run_py.diff` | 6dfa2756da5e5ef8af046861f8efaf46 | `diff -u p11_run.py.p87.84orig p11_run.py` on B70: NIMNIM patcher edits + **P87_VENDOR override** (one line, adaptation, see below). |
| `p87_vendor_vae_py.diff` | 5348995cde5e2ac4f1004a5d2195b16f | `diff -u vae.py.p87.orig vae.py` on B70 (53 lines; identical to NIMNIM `p87_vendor_on_chunk.patch`). |
| `p11_run.py.p87.1.fixed.scratch` | a9289b8cedf028956419b3f2d5db4818 | scratch only: the B70 p87 runner + the one-line fix (`_on_chunk = _on_chunk_finalize`); diff vs B70 tree = 1 line; not applied on B70 (no GPU retry in Phase 87). |

## Reference (NIMNIM originals, copied verbatim into this dir as read-only reference)

| file | what |
|---|---|
| `NOTES-P87-STREAM-MUX.md` | NIMNIM design: byte-identical argument, failure table, STREAM_MUX×ASYNC_IO×AUDIO_THREAD interaction matrix, wall estimate, assumptions A1–A7 (incl. the A1 note that the patcher was reconstructed against the p85 base md5 and the vendor snapshot md5 vs public master drift). |
| `VERIFICATION-P87.md` | NIMNIM verification plan: gates G1–G10, stop conditions, reported run format. **Phase-87 B70 result: G4/G5/G9/G10 FAIL because streaming fell back (P87.1)**; see `XPU_PORT_PHASE87.md` §0/§3. |

## B70 tree md5s (`/tmp/xuan-xpu-p87`, kept)

| path | md5 |
|---|---|
| `work/xpu/phase11/p11_run.py.p87.orig` (= p85 tree runner, = p86 `.p86.orig`) | 3b70db9420bedbac4c39e2bf6071e28a |
| `work/xpu/phase11/p11_run.py` (NIMNIM patcher + P87_VENDOR override) | **07ac259e50e7f8f739468d8f73232c74** |
| `work/xpu/phase11/p11_run.py.p85.orig` (worktree original, 5e63083b…) | 5e63083b56c395d4cbbd0c160a875b31 |
| `vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py.p87.orig` (= owner value) | 46834758bfc58a95c89706249fbc77ca |
| `vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py` (patched) | **b30098d1b6886cc6f4f1fd6f7d34a04f** |
| owner vendor `…/ComfyUI/comfy/ldm/minimax/vae.py` (untouched) | 46834758bfc58a95c89706249fbc77ca |
| vendor snapshot `sd.py` / `ops.py` | fb5879f9f71a9d4ba4ceac0322e1bbe0 / 096aeacedb7e12ff07d1c856c3d9a4d0 (= owner values) |
| `runs/p82_default_res8/out/final_latents.pt` | sha256 a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0 |
| `build/libp10dit.so` (not loaded by `--stage vae`) | 7451dda597980f80c4d8cfe64706d4e7 |
| `p87_run_vae.sh` / `p87_guard.sh` / `p87_consumer_unit.py` | 74a78665db767031c39be6b91ea97034 / 5831460d8c9d5c785a214fbdb1eb5dc6 / f33377d84ae1609a4627518ecef317cc |

## Adaptations vs NIMNIM (drift / deviations, all recorded)

1. **Patcher `--check` passed clean** on the p85-derived tree (all 6 runner contexts exactly once; all 6
   vendor contexts present; vendor `--check` printed a WARN that the snapshot md5 ≠ the public-master
   md5 the patcher was generated against — expected: owner snapshot 46834758… ≠ public master
   ff8c7c12…; per-context assertions are the real gate and all passed).
2. **P87_VENDOR override** (one line, same pattern as p86's `P86_VENDOR`; the p85 runner has no vendor
   override, so without it the tree's patched vendor snapshot could not be used without touching the
   owner vendor — not allowed):
   `VENDOR = os.environ.get("P87_VENDOR") or "/home/imbelliz/h3-intel/vendor/ComfyUI"`.
   This is the only difference between `p87_p11_run_py.diff` and the NIMNIM draft patch.
3. **P87.1 fix — missing callback binding (the root cause of the Phase-87 fallback).** NIMNIM's
   patcher defines `def _on_chunk_finalize(dec, write_pos)` inside `if _stream_req:` but never assigns
   it to `_on_chunk` (which stays `None`, line 220) — the decode wrapper passes
   `on_chunk_finalize=_on_chunk` → **`None`** → the vendor hook is never entered → `_parts_q` stays
   empty → the consumer blocks 600 s → timeout → fail-closed legacy fallback. The worktree copy of
   the patcher carries the one-line fix
   `_on_chunk = _on_chunk_finalize  # P87.1 fix` (md5 ed517639…); a scratch re-apply on the p85 base + the P87_VENDOR line gives md5 a9289b8c… (= B70 tree runner + 1 line); **not applied on B70** (Phase 87 was one gated run only, no retry).
4. `__pycache__` bytecode in `vendor_snapshot/` was copied from the p86 tree; the stale
   `vae.cpython-312.pyc` was removed before the run and regenerated at 04:34 from the patched source
   (so the patched module is what ran).
5. `p86_run_vae.sh` / p86 run log copied into the p87 tree as `*.ref` for reference only.

## Cross-check of the vendor hook semantics

- `on_chunk_finalize=None` default ⇒ byte-identical legacy decode; the hook is only called when not None.
- Called after `write_pos += copy_frames` (after the output_buffer copy is **enqueued**, not completed).
- `decode_temporal` has 7 `write_part` calls for 124f (6 chunk parts + final overlap), matching the plan.
- `decode` noncausal/still branches raise `NotImplementedError` if a callback is supplied (fail-closed).
- The hook receives `(dec, write_pos)` where `dec` is the CPU output buffer (verified:
  `intermediate_device() == cpu`).
