# Phase 87 — NIMNIM streaming chunked mux (`P11_VAE_STREAM_MUX=1`), ONE gated B70 run (item 370, Roadmap M1.4)

Single gated VAE-stage run on `/tmp/xuan-xpu-p87` (copy of the p85 tree) with the NIMNIM streaming
chunked mux toggle `P11_VAE_STREAM_MUX=1` plus the p85 host toggles
(`P11_VAE_TIMERS=1 P11_VAE_ASYNC_IO=1 P11_VAE_AUDIO_THREAD=1`), the same bit-identical p82 default
latents (sha256 a211c114…, 124f / 1344×768), the tree's vendor snapshot copy
(`/tmp/xuan-xpu-p87/vendor_snapshot/ComfyUI`, patched `comfy/ldm/minimax/vae.py` md5 b30098d1…,
owner file untouched 46834758…) selected via `P87_VENDOR`. No p86 profiling hooks; no weight-cache.

## Result (1 run, rc=0, gate PASS, **streaming fell back — P87.1 bug in the NIMNIM runner patch**)

| item | Phase 85 | Phase 86 | **p87 (streaming on)** |
|---|---:|---:|---:|
| wall_s | 65.747 | 65.372 | **610.054** (≈ 55.4 decode + 545.1 wait + legacy mux tail) |
| total_s | 62.208 | 61.613 | 606.305 |
| video_vae_decode_s | 55.415 | 55.407 | **55.436** (unchanged) |
| mux_s | 1.632 | 1.585 | 1.621 (legacy fallback mux) |
| t_uint8_d2h_s | 0.385 | 0.414 | **545.126** (consumer wait for a chunk that never came: `_parts_q.get(timeout=600)` → `Empty` at ~600 s after consumer start; decode ended at 55.4 s) |
| stream_mux | — | — | `stream_mux_fell_back: true`; log `stream mux: enabled (frames=124, 1344x768, …)` then `stream mux FAILED -> legacy whole-file fallback: Empty()` |
| VRAM peak MiB | 6,296 | 6,329 | 6,329 |
| host avail min MiB | 23,959 | 24,610 | 24,682 |
| power peak W / temp | 252 / 56·66 °C | 254 / 56·64 °C | 253 / 56·64 °C |
| resets / oops / oom / zombies | 0→0 | 0→0 | **0→0 / 0→0 / 0→0 / 0→0** |
| healthy | 3→3 | 3→3 | 3→3 |
| outputs | byte-identical anchors | byte-identical | **byte-identical** (legacy fallback mp4 3a4c13da…, wav d5bb3569…, frames 75ce3e6a…, 5 previews) |

**Root cause (P87.1)**: NIMNIM's runner patcher defines `_on_chunk_finalize(dec, write_pos)` but
never binds `_on_chunk = _on_chunk_finalize`; the decode wrapper passes
`on_chunk_finalize=_on_chunk` = `None` → the vendor hook is never entered → the consumer waits
`P11_VAE_STREAM_TIMEOUT_S` (600 s) → `Empty` → fail-closed legacy re-mux. The vendor hook itself
was present (signature check passed; module loaded from the patched snapshot: pyc regenerated
04:34 from b30098d1…). One-line fix in `xpu/phase87/patches/p87_p11_stream_mux_patcher.py`;
**not re-run on B70** (Phase 87 is one gated run only; no retry).

## Scripts (`scripts/`)

| file | md5 | what |
|---|---|---|
| `p87_run_vae.sh` | 74a78665db767031c39be6b91ea97034 | gated runner (clone of p86_run_vae.sh with `P11_VAE_STREAM_MUX=1`, `P87_VENDOR`, no P86 profiler export); baseline gate → 2 s xpu-smi + host samplers → `timeout -k 45 --signal=INT 900` → before/after gate → PASS/FAIL; no retry |
| `p87_guard.sh` | 5831460d8c9d5c785a214fbdb1eb5dc6 | CPU-only static guard: md5 identities, py_compile+AST (owner venv), patched vendor import + signature `on_chunk_finalize`, `torch.xpu.Event()` constructible, `intermediate_device()==cpu`; GUARD: PASS |
| `p87_consumer_unit.py` | f33377d84ae1609a4627518ecef317cc | CPU-only consumer unit: per-chunk uint8 conversion == whole-tensor conversion (True); synthetic 96×64 stream vs legacy container bytes differ (tiny-frame x264 framing; see file note) |
| `p82_mon_summ.py` | — | mon.log/host_mem.log summariser (same as Phase 82/86) |

## Runs (`runs/p87_stream_mux_124f/`)

`run.log` (17 lines: `stream mux: enabled …`, traceback `_queue.Empty`, `stream mux FAILED -> legacy
whole-file fallback: Empty()`, timings line incl. `stream_mux`), `timings_vae.json`,
`env_snapshot.txt`, `gate.log`, `mon.log` (262 RAW samples), `host_mem.log` (305 samples),
`mon_summary.json`, `rc.txt` (0), `wall.txt` (610.053838126), `out/` (mp4 5,429,415 B, wav 662,444 B,
5 previews, timings_vae.json; `frames_uint8.npy` 384 MB stays on B70
`/tmp/xuan-xpu-p87/runs/p87_stream_mux_124f/out/`).

No private data; no commit. Full report: `XPU_PORT_PHASE87.md`.
