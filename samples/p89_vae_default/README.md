# Phase 89 — default-ON VAE toggles + ONE gated default VAE run (item 390, Roadmap M1.4 close-out)

Single gated VAE-stage run on `/tmp/xuan-xpu-p89` (= `/tmp/xuan-xpu-p88` copy + the default-ON flip;
runner md5 **a0e85412…**, p88.orig **a9289b8c…**) with **NO `P11_VAE_*` env set** (the P11_VAE_STREAM_MUX /
P11_VAE_ASYNC_IO / P11_VAE_AUDIO_THREAD defaults are now ON; P11_VAE_TIMERS stays default OFF),
`P87_VENDOR=$R/vendor_snapshot/ComfyUI`, the same p82 default latents (sha256 a211c114…, 124f /
1344×768). No p86 profiling hooks; no rebuild; no commit.

## Result (1 run, rc=0, GPU run + all invariants OK, outputs byte-identical anchors)

The p89 script's original gate check (cloned from p88) returned `GATE: FAIL` only because it
required the `p84_segments` block, which exists only when `P11_VAE_TIMERS=1` — TIMERS is default OFF
in p89. Every other gate condition passed on that run; the gate script was corrected for the
default-mode invariants (no re-run). See `XPU_PORT_PHASE89.md` §3.

| item | Phase 85 B1 | Phase 86 | Phase 87 (fallback) | Phase 88 (stream) | **p89 default ON** |
|---|---:|---:|---:|---:|---:|
| wall_s | 65.747 | 65.372 | 610.054 | 61.646 | **61.710** |
| total_s | 62.208 | 61.613 | 606.305 | 60.345 | **60.405** |
| video_vae_decode_s | 55.415 | 55.407 | 55.436 | 55.467 | **55.465** |
| video_vae_load_s | 0.171 | 0.172 | 0.175 | 0.103 | **0.187** |
| mux_s | 1.632 | 1.585 | 1.621 | 57.9201 | **57.8674** (consumer full overlap) |
| t_uint8_d2h_s / t_mux_s | 0.385 / — | 0.414 / 1.585 | 545.126 / 1.621 | 0.1726 / 0.0452 | **n/a (TIMERS OFF), mux_s = consumer span** |
| stream_mux | — | — | `fell_back: true` | enabled, fell_back false, 124 | **enabled: true, fell_back: false, frames: 124** |
| VRAM peak MiB | 6,296 | 6,329 | 6,329 | 6,329 | **6,296** |
| host avail min MiB | 23,959 | 24,610 | 24,682 | 24,731 | **24,945** |
| power peak W / temp | 252 / 56·66 | 254 / 56·64 | 253 / 56·64 | 251 / 56·64 | **251 / 56·64 °C** |
| util peak / avg % | 100 / 77.5 | 100 / 81.4 | 100 / 9.5 | 100 / 83.5 | **100 / 83.4** |
| resets / oops / oom / zombies | 0→0 | 0→0 | 0→0 | 0→0 | **0→0 / 0→0 / 0→0 / 0→0** |
| healthy | 3→3 | 3→3 | 3→3 | 3→3 | **3→3** |
| outputs | byte-identical anchors | byte-identical | byte-identical (fallback) | byte-identical (streaming) | **byte-identical anchors (default path)** |

Output parity (sha256): mp4 `3a4c13da…` (5,429,415 B), wav `d5bb3569…` (662,444 B),
frames_uint8.npy `75ce3e6a…` (383,975,552 B, stays on B70), previews 000/031/062/093/123
`2e372494…` / `e6eed331…` / `ec59a466…` / `5284dc11…` / `a0b78a1d…` — all equal to the anchors.

## Scripts (`scripts/`)

| file | md5 | what |
|---|---|---|
| `p89_run_vae.sh` | 6cdff96b3cc6f7ec6129217bcf5f8f45 | gated runner (clone of p88_run_vae.sh; `R=/tmp/xuan-xpu-p89`; 900 s INT + 45 s grace; baseline gate; 2 s xpu-smi + host samplers; before/after gate; no retry). **Unsets** all P11_VAE_* (does NOT export any toggle) so the defaults take effect; gate check updated for default mode (no p84_segments; requires the stream_mux invariant + enabled/decoded lines + no fallback msg) |
| `p89_guard.sh` | dcb849bb5ea854e73e1efcdea09a85c8 | CPU-only static guard: md5 identities ×11, py_compile+AST, default-ON literals, P87.1 binding order, fail-closed literals, diff = 5 old / 7 new, vendor import+signature, Event constructible; GUARD: PASS |
| `p89_static_runner_check.py` | 81ec8fe98316e07f519e91d81872aebd | CPU-only check of toggle semantics (unset/0/1/mixed), binding order, vendor hook, fail-closed paths/RUNNER-CHECK: PASS |
| `p89_vae_defaults_on.diff` | 6cc63e4548ef17bca23abb400b3d77dd | the default-ON flip diff (p88 runner → p89 runner) |

## Runs (`runs/p89_vae_default_124f/`)

`run.log` (9 lines: `stream mux: enabled …`, no traceback, no `FAILED`/`DISABLED`, timings line),
`timings_vae.json`, `env_snapshot.txt` (all `P11_VAE_*` = `<unset>`), `gate.log`, `mon.log`
(28 RAW samples), `host_mem.log` (32 samples), `mon_summary.json`, `rc.txt` (0),
`wall.txt` (wall_s=61.710145213), `p89_run_console.out`, `out/` (mp4 5,429,415 B, wav 662,444 B,
5 previews, timings_vae.json; `frames_uint8.npy` 384 MB stays on B70
`/tmp/xuan-xpu-p89/runs/p89_vae_default_124f/out/`).

No private data; no commit. Full report: `XPU_PORT_PHASE89.md`.
