# Phase 91 — M3.1 Spectral Tracing reconcile + gated `P11_SPECTRAL=on` DiT run + CPU-only diagnosis

| file | md5 | what |
|---|---|---|
| `p91_spectral_reconciled_p11run.diff` | 4922e9b28c7b12f7d55d6c12b662dcaf | unified diff (`p11_run.py.p90.orig` a0e85412… → p91 `p11_run.py` 4f4c518a…): 5 removed / 116 added lines. Reconciled M3.1 spectral patch on the **p90 tree** runner (base 7451dda5… lib; p89 VAE default-ON toggles kept): `--spectral` + `P11_SPECTRAL` env fallback (default **off**), 2b spectral state builder (`PackedLayout` at the reduced grid → own cos/sin/segments/S'), `mod_segments_for(sigma, lay=None)` (layout→lay refactor, default = full layout), `model_step_spectral()` (downsample → reduced embed/upload/forward → unpatchify → out-of-place bilinear upsample → same scheduler inputs; fail-closed `except → model_step()`), `model_step_auto()` dispatch with `cur_reset` tracker (reset to S' and back to S), 2 sampler dispatch sites. Content = NIMNIM `p11_spectral_p11run.patch` sketch (base 5e63083b, p74/75 copy) applied cleanly to the p90 file (the sketch's `p90` context misses only by the 3 line-number shifts from the p89 toggle block + imports; the hunk content was re-anchored without touching the VAE/streaming code). |
| `p91_guard.sh` | 1e0744ec7a96650c748bb853ba8d0500 | CPU-only static guard on `/tmp/xuan-xpu-p91` (md5 identity incl. p90/p89/p82 trees untouched; AST + py_compile; p89 default-ON literals; P87.1 binding; fail-closed literals; spectral literals; diff re-apply check; runner script static checks; runs `test_spectral_host_py.py`, `p89_static_runner_check.py` (scope-aware) and `p91_selftest_runner.py`) → **GUARD: PASS** (`p91_guard.out`) |
| `p91_selftest_runner.py` | 8409430ebbeb1e1c0bc0ba216fcc79dc | CPU self-test of the spectral runner slices with a mock `P10Lib` on torch CPU (tiny synthetic cell; zero XPU tensor): off = inert (1 reset, full S), on = steps 0-1 S' then back to S (**no fallback line**), speed = steps 0-2, fail-closed fallback exercised, audio path bit-equal to full-res, real-cell S'=17020 / 9768 arithmetic → **PASS** |
| `p91_run_spectral.sh` | 32cf4b871fcde79d446bdb0fb1ae978a | gated single-run driver (`--stage dit`, timeout INT+45 s grace, clean-baseline gate exit 4, 2 s xpu-smi + host samplers, no retry): requires the `spectral mode=` line for on/speed, **fails the gate on the fail-closed line**; sha256 anchor check only for `off` |
| `p91_latent_cmp.py` | ee36c0d8bacebce79eb339ca74eb1198 | CPU-only latent compare (relL2 / cos / maxabs / finite / bit-equal, per-latent-t relL2) vs the p90 anchor (`runs/p82_default_res8/out/final_latents.pt` a211c114…) |
| `p91_latent_from_logs.py` | 3b192ff1f5b89cb0415dc1fa3f68a872 | pure-python parse of per-step x_v/x_a rms from the runner logs (anchor vs spectral) |
| `p91_probe_a.py` | f3650a7f4f378da0c772891616631016 | CPU-side probe A: p10_reset(S)→forward→upload → p10_reset(S'=17020)→forward → p10_reset(S)→forward with host tensors, valid `mod_segments_for`-style rows, P10_VSCALE 2^-12: **A1 == A1b == A3 bit-exact** (video+audio) |
| `p91_probe_b.py` | 80ded18ee26ae89f39918efed4f3fe89 | CPU-side probe B: S' tables vs full-table-first-S' control: both finite; `low` layout audio rows differ from full audio rows (the audio positions depend on the video frame grid's w_grid) |
| `p91_probe_c.py` | b2f69d6cd8dff291e32a7f8aee10eb08 | CPU-side probe C (mock lib, real runner slices): the spectral step's float32 casts / audio detach: audio velocity per step bit-equal to the full-res step for all steps; shapes (1,24,2,6,12)/(1,32,2,3) |
| `p91_probe_d.py` | 42b54db72899f3b5382566dd1a98d336 | CPU-side probe D: full tables D1 vs D2(S' tables) vs D3(S' with truncated full tables) vs D4(full after round-trip): D1 == D4 bit-exact; D2/D3 finite; D2 vs D3 relL2 0.34 |
| `p91_probe_e.py` | 502b3fe1d79ef365f9e368c991529001 | CPU-side probe E: the input-side down/up-sample shapes/dtype on the real latent (rows_low (16576,96) f32; constant preserved 0.0; embed(0) full/low finite; corr 0.378) |
| `p91_cpu_so_reset_probe.py` | 62f6ff9027485de0ba212cc5aa8cc9eb | first CPU-only lib probe: open 11 s; reset 37740→17020→37740 accepted (reset 21→12→17 ms; ws 2,806.9 → 2,019.7 → 2,806.9 MiB), embed(0) 37296→16576 rows, forward 24.6 s / 7.6 s / 24.4 s |
| `test_spectral_host_py.py` | cbbbd43785ac9e52f7a1bc35ce8fd4a0 | copy of the NIMNIM host mirror (unchanged; 13/13 PASS on B70) |
| `p91_guard.out` | ebccd01878e9c441a2f81cbe021909f3 | guard output (GUARD: PASS) |

All scripts are also present on B70 in `/tmp/xuan-xpu-p91/` (same names) and in `samples/p91_spectral/`
(run logs, monitor summaries, latent compare, probe outputs). Nothing committed; p90/p89/p82 trees,
owner venv / vendor / models and the NIMNIM/bot-2 files were read-only.

## What Phase 91 established (details in `XPU_PORT_PHASE91.md`)

- **Reconcile/merge**: p91 tree = p90 copy (`/tmp/xuan-xpu-p91`); only `work/xpu/phase11/p11_run.py`
  changed (a0e85412 → 4f4c518a; `.p90.orig` backup kept; lib 7451dda5, vendor b30098d1, TE cache,
  anchor a211c114 all unchanged). Guard/static/self-test PASS.
- **Run 1 (`spectral_on_124f`, `P11_SPECTRAL=on`)**: GATE PASS, rc=0, resets 0→0, Oops/OOM/zombie 0,
  healthy 3; DiT wall **182.264 s** (load 11.98 / refiner 0.73 / sampler 168.53), spectral steps
  forward 7,672 / 7,491 ms (attn 3,847 / 3,863, kv 1,654 / 1,530, mlp 1,535 / 1,492);
  VRAM peak 25,150 MiB, host avail min 27,664 MiB, power 399 W, 68/74 °C.
  **Quality gate FAIL**: video relL2 **1.1118** (cos 0.3099), audio **not** bit-identical
  (relL2 0.694, cos 0.768) even though the audio code path is untouched.
- **Run 2 (`speed`)**: NOT run (per the task rule: gate fail → stop, no retry, no speed).
- **Probes (owner-approved, CPU-side host tensors only; 1 process each, resets 0, VRAM idle 228 MiB)**:
  p10_reset(S') → forward → p10_reset(S) → forward is **bit-exact** vs a clean full-S run (A/D);
  the S' path is well-formed (finite, D2/D3), the low-layout audio rows differ from the full audio
  rows (audio RoPE depends on the video grid width); the spectral step's I/O bookkeeping makes no
  audio difference (C).
